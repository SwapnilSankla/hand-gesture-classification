"""Train a Track A reranker on the IoU of fold-held-out refined boxes."""

import argparse
import csv
import json
from pathlib import Path
from random import Random

import joblib
import numpy as np
from PIL import Image
from sklearn.ensemble import HistGradientBoostingRegressor

from .data import read_annotations, split_by_person
from .refine_track_a_boxes import (
    TRAIN_MIN_IOU,
    anchor_corners,
    cached_box_geometry,
    correction_targets,
    fit_refiners,
    ious_for_boxes,
    refine_boxes,
)
from .rerank_track_a import best_ranked_index, person_fold_assignments, ranking_features, shortlist
from .train_track_a import image_path


def read_predictions(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("dataset/track_a_data"))
    parser.add_argument("--cache-dir", type=Path, default=Path("artifacts/track_a_reranked_top50_nms50"))
    parser.add_argument("--refiner-dir", type=Path, default=Path("artifacts/track_a_refined"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/track_a_reranked_after_refinement"))
    args = parser.parse_args()

    reference = json.loads((args.cache_dir / "metrics.json").read_text(encoding="utf-8"))
    seed = reference["seed"]
    train, test = split_by_person(list(read_annotations(args.data_dir / "train.csv")), test_size=0.2, seed=seed)
    train_sample = Random(seed).sample(train, reference["train_photos"])
    test_sample = Random(seed).sample(test, reference["local_test_photos"])
    if {row.user_id for row in train_sample} & {row.user_id for row in test_sample}:
        raise ValueError("A training person appears in the local test sample.")
    photo_folds = person_fold_assignments(train_sample, seed)
    if np.bincount(photo_folds).tolist() != reference["fold_scoring_photos"]:
        raise ValueError("The person-grouped folds must match the cached run.")

    with np.load(args.cache_dir / "training_candidates.npz") as cache:
        features, original_ious = cache["features"], cache["ious"]
    anchors, truth, counts = cached_box_geometry(features, original_ious, train_sample, reference["shortlist_limit"])
    candidate_folds = np.repeat(photo_folds, counts)
    post_ious = np.empty_like(original_ious)
    fold_stats = []
    for fold in range(len(reference["fold_scoring_photos"])):
        fit = (candidate_folds != fold) & (original_ious >= TRAIN_MIN_IOU)
        score = candidate_folds == fold
        print(f"Fitting fold {fold + 1} refiners on {fit.sum():,} boxes and refining {score.sum():,} held-out boxes.", flush=True)
        refiners = fit_refiners(features[fit], correction_targets(anchors[fit], truth[fit]), seed)
        refined = refine_boxes(anchor_corners(anchors[score]), features[score], refiners)
        actual = truth[score]
        post_ious[score] = ious_for_boxes(refined, np.hstack((actual[:, :2], actual[:, :2] + actual[:, 2:])))
        fold_stats.append({"fold": fold + 1, "refiner_training_boxes": int(fit.sum()), "held_out_boxes": int(score.sum())})

    print(f"Training the reranker on {len(post_ious):,} post-refinement IoU targets.", flush=True)
    reranker = HistGradientBoostingRegressor(max_iter=120, min_samples_leaf=40, early_stopping=False, random_state=seed)
    reranker.fit(features, post_ious)
    del features, original_ious, anchors, truth

    detector = joblib.load(reference["detector"])
    previous_ranker = joblib.load(args.cache_dir / "reranker.joblib")
    refiners = joblib.load(args.refiner_dir / "refiner.joblib")
    previous = read_predictions(args.refiner_dir / "local_predictions.csv")
    if [row.image_id for row in test_sample] != [row["image_id"] for row in previous]:
        raise ValueError("The local test photo IDs must match the saved refinement run.")

    print(f"Comparing the two box selection policies on {len(test_sample)} local test photos.", flush=True)
    photos = args.data_dir / "photos/train"
    results = []
    for row, saved in zip(test_sample, previous, strict=True):
        with Image.open(image_path(photos, row)) as photo:
            windows = shortlist(photo, detector, reference["shortlist_limit"], reference["nms_iou"])
            if not windows:
                results.append((row.image_id, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0))
                continue
            vectors = ranking_features(windows, photo.size, reference["hog_grid"])
            boxes = np.asarray([window.box for window in windows]) / (photo.width, photo.height, photo.width, photo.height)
        refined = refine_boxes(boxes, vectors, refiners)
        x, y, w, h = row.box
        overlaps = ious_for_boxes(refined, np.asarray((x, y, x + w, y + h)))
        old_index = best_ranked_index(previous_ranker, vectors)
        new_index = best_ranked_index(reranker, vectors)
        if not np.isclose(overlaps[old_index], float(saved["refined_iou"]), atol=1e-12, rtol=1e-10):
            raise ValueError(f"The original refinement result differs for photo {row.image_id}.")
        results.append((row.image_id, *refined[new_index], overlaps[old_index], overlaps[new_index], overlaps.max()))

    metrics = {
        "local_test_photos": len(results),
        "training_candidates": len(post_ious),
        "folds": fold_stats,
        "detector": reference["detector"],
        "refiner": str(args.refiner_dir / "refiner.joblib"),
        "shortlist_limit": reference["shortlist_limit"],
        "nms_iou": reference["nms_iou"],
    }
    for index, label in enumerate(("rank_then_refine", "refine_then_rank", "best_available"), start=5):
        values = np.asarray([row[index] for row in results])
        metrics[label] = {"mean_iou": float(values.mean()), "fraction_iou_at_least_0_5": float((values >= 0.5).mean())}
        print(f"{label}: mean IoU {values.mean():.4f}, share at IoU ≥ 0.5 {(values >= 0.5).mean():.2%}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(reranker, args.output_dir / "reranker.joblib")
    (args.output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    with (args.output_dir / "local_predictions.csv").open("w", encoding="utf-8", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(["image_id", "left", "top", "right", "bottom", "rank_then_refine_iou", "refine_then_rank_iou", "best_refined_iou"])
        writer.writerows(results)


if __name__ == "__main__":
    main()
