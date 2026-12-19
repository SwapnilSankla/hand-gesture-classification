"""Train a pairwise box ranker from cached Track A shortlists."""

import argparse
import csv
import json
from pathlib import Path
from random import Random

import joblib
import numpy as np
from xgboost import XGBRanker

from .data import read_annotations, split_by_person
from .rerank_track_a import SHORTLIST_SIZE, score_photo


def shortlist_sizes(positions: np.ndarray) -> np.ndarray:
    """Recover photo groups from the saved zero-based SVM rank of each box."""
    starts = np.flatnonzero(positions == 0)
    if not starts.size or starts[0] != 0:
        raise ValueError("The candidate cache must start with a rank-zero box.")
    ends = np.r_[starts[1:], positions.size]
    sizes = ends - starts
    if np.any(sizes > SHORTLIST_SIZE) or any(
        not np.array_equal(positions[start:end], np.arange(end - start))
        for start, end in zip(starts, ends, strict=True)
    ):
        raise ValueError("The cached boxes must contain complete shortlists in SVM rank order.")
    return sizes


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("dataset/track_a_data"))
    parser.add_argument("--cache-dir", type=Path, default=Path("artifacts/track_a_reranked_fine_hog"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/track_a_reranked_pairwise"))
    args = parser.parse_args()

    reference = json.loads((args.cache_dir / "metrics.json").read_text(encoding="utf-8"))
    with np.load(args.cache_dir / "training_candidates.npz") as cache:
        features, ious = cache["features"], cache["ious"]
    if features.shape != (ious.size, 448) or reference["hog_grid"] != 7:
        raise ValueError("Pairwise training expects the 448-feature HOG candidate cache.")
    group_sizes = shortlist_sizes(features[:, -5])
    if group_sizes.size != reference["reranker_training_photos_with_candidates"]:
        raise ValueError("The candidate groups do not match the recorded photo count.")

    seed = reference["seed"]
    detector = joblib.load(reference["detector"])
    train, test = split_by_person(list(read_annotations(args.data_dir / "train.csv")), test_size=0.2, seed=seed)
    train_sample = Random(seed).sample(train, reference["train_photos"])
    test_sample = Random(seed).sample(test, reference["local_test_photos"])
    if {row.user_id for row in train_sample} & {row.user_id for row in test_sample}:
        raise ValueError("A training person appears in the local test sample.")
    with (args.cache_dir / "local_predictions.csv").open(encoding="utf-8", newline="") as source:
        reference_predictions = list(csv.DictReader(source))
    if [row.image_id for row in test_sample] != [row["image_id"] for row in reference_predictions]:
        raise ValueError("The test photo IDs must match the original run.")

    print(f"Fitting a pairwise ranker on {ious.size:,} boxes across {group_sizes.size:,} shortlists.", flush=True)
    ranker = XGBRanker(
        objective="rank:pairwise", tree_method="hist", lambdarank_pair_method="topk",
        lambdarank_num_pair_per_sample=SHORTLIST_SIZE, n_estimators=120, max_depth=5,
        learning_rate=0.1, random_state=seed, n_jobs=6,
    )
    ranker.fit(features, (ious >= 0.5).astype(np.uint8), group=group_sizes)

    print(f"Scoring {len(test_sample):,} local test photos.", flush=True)
    photos = args.data_dir / "photos/train"
    results = [score_photo(photos, row, detector, ranker, hog_grid=7) for row in test_sample]
    for result, previous in zip(results, reference_predictions, strict=True):
        if (
            result.candidate_count != int(previous["candidate_count"])
            or result.best_candidate_iou != float(previous["best_candidate_iou"])
            or result.original_iou != float(previous["original_iou"])
        ):
            raise ValueError(f"The shortlist no longer matches for photo {result.image_id}.")

    overlaps = np.asarray([row.reranked_iou for row in results])
    metrics = {
        "seed": seed,
        "objective": "rank:pairwise",
        "fold_scoring_photos": reference["fold_scoring_photos"],
        "training_shortlists": int(group_sizes.size),
        "training_candidates": int(ious.size),
        "ranking_features": features.shape[1],
        "local_test_photos": len(results),
        "detector": reference["detector"],
        "mean_iou": float(overlaps.mean()),
        "fraction_iou_at_least_0_5": float((overlaps >= 0.5).mean()),
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    ranker.save_model(args.output_dir / "reranker.ubj")
    (args.output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    with (args.output_dir / "local_predictions.csv").open("w", encoding="utf-8", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(["image_id", "x", "y", "w", "h", "iou", "best_candidate_iou", "candidate_count"])
        writer.writerows((row.image_id, *row.box_xywh, row.reranked_iou, row.best_candidate_iou, row.candidate_count) for row in results)
    print(f"Mean IoU {metrics['mean_iou']:.4f}. Share at IoU ≥ 0.5: {metrics['fraction_iou_at_least_0_5']:.2%}.")


if __name__ == "__main__":
    main()
