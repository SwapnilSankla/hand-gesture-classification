"""Train and score the course's Track A HOG and linear SVM baseline."""

import argparse
import csv
import json
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from random import Random
from time import perf_counter

import joblib
import numpy as np
from joblib import Parallel, delayed
from numpy.typing import NDArray
from PIL import Image
from sklearn.svm import LinearSVC

from .data import HandAnnotation, normalized_box_to_pixels, read_annotations, split_by_person
from .detection import (
    Box,
    ScoredWindow,
    aligned_hand_features,
    box_iou,
    crop_detection_window,
    hog_blocks,
    non_maximum_suppression,
    sample_training_windows,
    scan_windows,
)


@dataclass(frozen=True)
class LocalPrediction:
    image_id: str
    box_xywh: Box
    iou: float
    detected: bool
    top_ranked_iou: float


def image_path(photos: Path, row: HandAnnotation) -> Path:
    return photos / f"{row.image_id}.jpg"


def annotated_box(row: HandAnnotation, image_size: tuple[int, int]) -> Box:
    """Convert the annotation to pixel edges without rounding for IoU scoring."""
    x, y, w, h = row.box
    width, height = image_size
    return x * width, y * height, (x + w) * width, (y + h) * height


def initial_features(
    photos: Path, rows: list[HandAnnotation], rng: Random
) -> tuple[list[NDArray[np.float32]], list[int]]:
    features: list[NDArray[np.float32]] = []
    labels: list[int] = []
    for row in rows:
        with Image.open(image_path(photos, row)) as photo:
            truth = normalized_box_to_pixels(row.box, photo.size)
            hand, background = sample_training_windows(truth, photo.size, rng)
            features.append(hog_blocks(crop_detection_window(photo, hand)).ravel())
            labels.append(1)
            for box in background:
                features.append(hog_blocks(crop_detection_window(photo, box)).ravel())
                labels.append(0)
    return features, labels


def hard_negative_features(windows: Iterable[ScoredWindow], truth: Box) -> list[NDArray[np.float32]]:
    false_positives = (window for window in windows if box_iou(window.box, truth) < 0.1)
    distinct = non_maximum_suppression(false_positives, limit=3)
    return [window.features.copy() for window in distinct]


def mine_photo(photos: Path, row: HandAnnotation, model: LinearSVC) -> list[NDArray[np.float32]]:
    with Image.open(image_path(photos, row)) as photo:
        return hard_negative_features(scan_windows(photo, model), annotated_box(row, photo.size))


def aligned_features_for_photo(photos: Path, row: HandAnnotation) -> list[NDArray[np.float32]]:
    with Image.open(image_path(photos, row)) as photo:
        return aligned_hand_features(photo, annotated_box(row, photo.size))


def mine_hard_negatives(
    photos: Path, rows: list[HandAnnotation], model: LinearSVC, workers: int = 1
) -> list[NDArray[np.float32]]:
    negatives: list[NDArray[np.float32]] = []
    with Parallel(n_jobs=workers, return_as="generator") as parallel:
        photo_results = parallel(delayed(mine_photo)(photos, row, model) for row in rows)
        for index, windows in enumerate(photo_results, start=1):
            negatives.extend(windows)
            if index % 100 == 0:
                print(f"  Scanned {index:,}/{len(rows):,} training photos.", flush=True)
    return negatives


def score_photos(
    photos: Path, rows: list[HandAnnotation], model: LinearSVC
) -> tuple[list[LocalPrediction], float]:
    results: list[LocalPrediction] = []
    detection_seconds = 0.0
    for index, row in enumerate(rows, start=1):
        with Image.open(image_path(photos, row)) as photo:
            start = perf_counter()
            # Suppressing overlapping boxes always leaves the highest-scoring box intact.
            highest = max(scan_windows(photo, model, best_per_scale=True), key=lambda item: item.score, default=None)
            detection_seconds += perf_counter() - start
            top_iou = box_iou(highest.box, annotated_box(row, photo.size)) if highest is not None else 0.0
            if highest is not None and highest.score > 0:
                left, top, right, bottom = highest.box
                width, height = photo.size
                box = (left / width, top / height, (right - left) / width, (bottom - top) / height)
                result = LocalPrediction(row.image_id, box, top_iou, True, top_iou)
            else:
                result = LocalPrediction(row.image_id, (0.0, 0.0, 0.0, 0.0), 0.0, False, top_iou)
            results.append(result)
        if index % 100 == 0:
            print(f"  Scored {index:,}/{len(rows):,} local test photos.", flush=True)
    return results, detection_seconds


def summarize_predictions(results: list[LocalPrediction]) -> dict[str, float | int]:
    ious = np.asarray([row.iou for row in results])
    top_ious = np.asarray([row.top_ranked_iou for row in results])
    return {
        "mean_iou": float(ious.mean()),
        "fraction_iou_at_least_0_5": float((ious >= 0.5).mean()),
        "fraction_iou_at_least_0_75": float((ious >= 0.75).mean()),
        "missed_detections": sum(not row.detected for row in results),
        "top_ranked_mean_iou": float(top_ious.mean()),
        "top_ranked_fraction_iou_at_least_0_5": float((top_ious >= 0.5).mean()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("dataset/track_a_data"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/track_a_baseline"))
    parser.add_argument("--train-photos", type=int, default=400)
    parser.add_argument("--test-photos", type=int, default=400, help="Use 0 for the entire local test split.")
    parser.add_argument("--mining-workers", type=int, default=1, help="Parallel processes for scanning training photos.")
    parser.add_argument("--class-weight", choices=("balanced",), help="Give hand and background equal total weight.")
    parser.add_argument("--aligned-positives", action="store_true", help="Add positive windows from the scanner's grid.")
    args = parser.parse_args()
    if args.mining_workers < 1:
        parser.error("Mining requires at least one worker.")

    seed = 42
    rng = Random(seed)
    all_rows = list(read_annotations(args.data_dir / "train.csv"))
    train, test = split_by_person(all_rows, test_size=0.2, seed=seed)
    if not 0 < args.train_photos <= len(train) or not 0 <= args.test_photos <= len(test):
        parser.error("Photo counts must fit the corresponding split. Training requires at least one photo.")
    train_sample = rng.sample(train, args.train_photos)
    test_sample = Random(seed).sample(test, args.test_photos) if args.test_photos else test
    train_people = {row.user_id for row in train_sample}
    test_people = {row.user_id for row in test_sample}
    if train_people & test_people:
        raise ValueError("The training and local test photos contain the same people.")

    photos = args.data_dir / "photos/train"
    print(f"Extracting HOG features from {len(train_sample):,} training photos.", flush=True)
    features, labels = initial_features(photos, train_sample, rng)
    initial_negatives = labels.count(0)
    if not initial_negatives:
        raise ValueError("No background windows fit the sampled training photos.")
    aligned_count = 0
    aligned_photos = 0
    if args.aligned_positives:
        print("Extracting scanner-aligned positives.", flush=True)
        with Parallel(n_jobs=args.mining_workers, return_as="generator") as parallel:
            photo_results = parallel(delayed(aligned_features_for_photo)(photos, row) for row in train_sample)
            for index, windows in enumerate(photo_results, start=1):
                features.extend(windows)
                labels.extend([1] * len(windows))
                aligned_count += len(windows)
                aligned_photos += bool(windows)
                if index % 1000 == 0:
                    print(f"  Processed {index:,}/{len(train_sample):,} training photos.", flush=True)
        print(f"Added {aligned_count:,} positives from {aligned_photos:,} photos.", flush=True)
    model = LinearSVC(C=0.01, random_state=seed, class_weight=args.class_weight)
    model.fit(np.stack(features), labels)

    print("Mining false positives on the training photos.", flush=True)
    hard_negatives = mine_hard_negatives(photos, train_sample, model, args.mining_workers)
    print(f"Retraining with {len(hard_negatives):,} mined negative windows.", flush=True)
    features.extend(hard_negatives)
    labels.extend([0] * len(hard_negatives))
    model.fit(np.stack(features), labels)

    print(f"Scoring {len(test_sample):,} of {len(test):,} local test photos.", flush=True)
    results, detection_seconds = score_photos(photos, test_sample, model)
    metrics = {
        "seed": seed,
        "class_weight": args.class_weight,
        "train_photos": len(train_sample),
        "train_people": len(train_people),
        "initial_negative_windows": initial_negatives,
        "aligned_positive_windows": aligned_count,
        "photos_with_aligned_positives": aligned_photos,
        "hard_negative_windows": len(hard_negatives),
        "local_test_photos": len(test_sample),
        "local_test_photos_available": len(test),
        "local_test_people": len(test_people),
        "shared_people": 0,
        **summarize_predictions(results),
        "detection_ms_per_image": 1000 * detection_seconds / len(results),
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, args.output_dir / "model.joblib")
    (args.output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    with (args.output_dir / "local_predictions.csv").open("w", encoding="utf-8", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(["image_id", "x", "y", "w", "h", "iou", "detected", "top_ranked_iou"])
        writer.writerows((row.image_id, *row.box_xywh, row.iou, row.detected, row.top_ranked_iou) for row in results)
    print(f"Mean IoU: {metrics['mean_iou']:.4f}")
    print(f"Model and local test results saved to {args.output_dir}")


if __name__ == "__main__":
    main()
