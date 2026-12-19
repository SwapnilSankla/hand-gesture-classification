"""Compare the frozen colour and hard-negative rerankers on fresh local test users."""

import argparse
import csv
import json
from pathlib import Path
from random import Random

import joblib
import numpy as np
from joblib import Parallel, delayed, parallel_config
from PIL import Image
from sklearn.svm import LinearSVC

from .color_contours import ContourSettings
from .data import HandAnnotation, read_annotations, split_by_person
from .refine_track_a_boxes import ious_for_boxes, refine_boxes
from .rerank_track_a import BoxRanker, best_ranked_index, ranking_features, shortlist
from .rerank_track_a_rectangles import ASPECT_RATIOS, expanded_candidates, load_predictions
from .train_track_a import image_path


TEST_SIZE = 2000
BATCH_SIZE = 20


def score_photos(
    rows: list[HandAnnotation], photos: Path, detector: LinearSVC, settings: dict,
    rankers: tuple[BoxRanker, BoxRanker], refiners: tuple, colour: ContourSettings,
) -> list[tuple[float, float, float]]:
    scores = []
    for row in rows:
        with Image.open(image_path(photos, row)) as photo:
            windows = shortlist(photo, detector, settings["shortlist_limit"], settings["nms_iou"])
            if not windows:
                scores.append((0.0, 0.0, 0.0))
                continue
            square = ranking_features(windows, photo.size, settings["hog_grid"])
            boxes = np.asarray([window.box for window in windows]) / (photo.width, photo.height, photo.width, photo.height)
            all_boxes, vectors, ranking_vectors, _ = expanded_candidates(photo, boxes, square, colour)
        adjusted = refine_boxes(all_boxes, vectors, refiners)
        x, y, w, h = row.box
        overlaps = ious_for_boxes(adjusted, np.asarray((x, y, x + w, y + h)))
        first, second = (best_ranked_index(ranker, ranking_vectors) for ranker in rankers)
        scores.append((float(overlaps[first]), float(overlaps[second]), float(overlaps.max())))
    return scores


def summarize(scores: np.ndarray) -> dict:
    successes = scores >= 0.5
    return {
        "mean_iou": float(scores.mean()),
        "count_iou_at_least_0_5": int(successes.sum()),
        "fraction_iou_at_least_0_5": float(successes.mean()),
    }


def mean_gain_interval(delta: np.ndarray, users: list[str], seed: int) -> list[float]:
    _, groups, counts = np.unique(users, return_inverse=True, return_counts=True)
    sums = np.bincount(groups, weights=delta)
    rng = np.random.default_rng(seed)
    replicates = np.empty(10000)
    for chunk in np.array_split(replicates, 10):
        sampled = rng.integers(0, len(counts), size=(len(chunk), len(counts)))
        chunk[:] = sums[sampled].sum(axis=1) / counts[sampled].sum(axis=1)
    return np.quantile(replicates, [0.025, 0.975]).tolist()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("dataset/track_a_data"))
    parser.add_argument("--cache-dir", type=Path, default=Path("artifacts/track_a_reranked_top50_nms50"))
    parser.add_argument("--colour-dir", type=Path, default=Path("artifacts/track_a_rectangles_colour"))
    parser.add_argument("--hard-negative-dir", type=Path, default=Path("artifacts/track_a_rectangles_hard_negatives"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/track_a_reranker_comparison_2000"))
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    sources = (args.colour_dir, args.hard_negative_dir)
    if args.workers < 1:
        parser.error("The number of workers must be positive.")
    if args.output_dir.resolve() in {path.resolve() for path in (*sources, args.cache_dir)}:
        parser.error("Use a separate output directory from the saved runs.")

    settings = json.loads((args.cache_dir / "metrics.json").read_text(encoding="utf-8"))
    base_metrics, mined_metrics = [
        json.loads((path / "metrics.json").read_text(encoding="utf-8")) for path in sources
    ]
    if base_metrics["colour_settings"] != mined_metrics["colour_settings"] or any(
        tuple(metrics["aspect_ratios"]) != ASPECT_RATIOS for metrics in (base_metrics, mined_metrics)
    ):
        raise ValueError("The saved rerankers must share colour settings and candidate geometry.")
    colour = ContourSettings(**base_metrics["colour_settings"])
    detector_path = Path(settings["detector"])
    detector = joblib.load(detector_path)
    base_model, mined_model = [joblib.load(path / "model.joblib") for path in sources]
    refiners = base_model["refiners"]
    if joblib.hash(refiners) != joblib.hash(mined_model["refiners"]):
        raise ValueError("The saved rerankers must share the same box refiner.")
    rankers = (base_model["ranker"], mined_model["ranker"])
    seed = settings["seed"]
    train, test = split_by_person(
        list(read_annotations(args.data_dir / "train.csv")), test_size=0.2, seed=seed,
    )
    original = Random(seed).sample(test, settings["local_test_photos"])
    prior_predictions = [load_predictions(path / "local_predictions.csv") for path in sources]
    if any([row.image_id for row in original] != [row["image_id"] for row in prior] for prior in prior_predictions):
        raise ValueError("The original local test IDs must match both saved runs.")
    excluded_people = {row.user_id for row in original}
    eligible = [row for row in test if row.user_id not in excluded_people]
    if len(eligible) < TEST_SIZE:
        raise ValueError(f"Need {TEST_SIZE:,} eligible test photos, found {len(eligible):,}.")
    sample = Random(seed).sample(eligible, TEST_SIZE)
    users = [row.user_id for row in sample]
    if set(users) & ({row.user_id for row in train} | excluded_people):
        raise ValueError("The comparison includes a training user or a user from the original local test.")

    score_args = (args.data_dir / "photos/train", detector, settings, rankers, refiners, colour)
    print(f"Scoring {len(sample):,} photos from {len(set(users)):,} fresh users with {args.workers} workers.", flush=True)
    print("First checking the shared scoring path against saved predictions.", flush=True)
    with parallel_config(backend="loky", inner_max_num_threads=1):
        with Parallel(n_jobs=args.workers, return_as="generator") as parallel:
            # Replay a small slice of both saved runs through the exact comparison path.
            checks = list(parallel([delayed(score_photos)(original[:BATCH_SIZE], *score_args)]))[0]
            for index, overlap in enumerate(np.asarray(checks).T[:2]):
                expected = [float(row["expanded_iou"]) for row in prior_predictions[index][:BATCH_SIZE]]
                np.testing.assert_allclose(overlap, expected, atol=1e-12, rtol=1e-10)

            scored = parallel(
                delayed(score_photos)(sample[start:start + BATCH_SIZE], *score_args)
                for start in range(0, len(sample), BATCH_SIZE)
            )
            scores = []
            for batch in scored:
                scores.extend(batch)
                if len(scores) % 200 == 0:
                    print(f"  Scored {len(scores):,}/{len(sample):,} photos.", flush=True)

    baseline, hard_negative, best = np.asarray(scores).T
    report = {
        "seed": seed,
        "eligible_photos": len(eligible),
        "original_test_users_excluded": len(excluded_people),
        "test_photos": len(sample),
        "test_users": len(set(users)),
        "detector": str(detector_path),
        "model_paths": [str(path / "model.joblib") for path in sources],
        "colour_cues": summarize(baseline),
        "hard_negative": summarize(hard_negative),
        "best_refined_candidate": summarize(best),
        "mean_iou_gain_ci_95_by_user": mean_gain_interval(hard_negative - baseline, users, seed),
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "predictions.csv").open("w", encoding="utf-8", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(("image_id", "user_id", "colour_iou", "hard_negative_iou", "best_refined_iou"))
        writer.writerows((row.image_id, row.user_id, *iou) for row, iou in zip(sample, scores, strict=True))
    serialized = json.dumps(report, indent=2) + "\n"
    (args.output_dir / "metrics.json").write_text(serialized, encoding="utf-8")
    print(serialized, end="")


if __name__ == "__main__":
    main()
