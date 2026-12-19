"""Train and evaluate a color-segmentation and contour detector for Track A."""

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path
from random import Random
from time import perf_counter

import joblib
import numpy as np
from joblib import Parallel, delayed
from PIL import Image
from sklearn.ensemble import RandomForestRegressor

from .color_contours import ContourSettings, contour_candidates
from .data import HandAnnotation, read_annotations, split_by_person
from .detection import Box, box_iou
from .train_track_a import annotated_box, image_path


@dataclass(frozen=True)
class ContourPrediction:
    image_id: str
    box_xywh: Box
    iou: float
    best_available_iou: float
    detected: bool


def training_rows(
    photos: Path, row: HandAnnotation, settings: ContourSettings
) -> list[tuple[tuple[float, ...], float]]:
    with Image.open(image_path(photos, row)) as photo:
        truth = annotated_box(row, photo.size)
        return [(candidate.features, box_iou(candidate.box, truth)) for candidate in contour_candidates(photo, settings)]


def score_photo(
    photos: Path, row: HandAnnotation, model: RandomForestRegressor, settings: ContourSettings = ContourSettings()
) -> ContourPrediction:
    with Image.open(image_path(photos, row)) as photo:
        truth = annotated_box(row, photo.size)
        candidates = contour_candidates(photo, settings)
        if not candidates:
            return ContourPrediction(row.image_id, (0.0, 0.0, 0.0, 0.0), 0.0, 0.0, False)

        # Rank by predicted IoU. The true box is used only to score the result.
        scores = model.predict([candidate.features for candidate in candidates])
        best = candidates[int(scores.argmax())].box
        left, top, right, bottom = best
        width, height = photo.size
        box = (left / width, top / height, (right - left) / width, (bottom - top) / height)
        iou = box_iou(best, truth)
        best_available_iou = max(box_iou(candidate.box, truth) for candidate in candidates)
        return ContourPrediction(row.image_id, box, iou, best_available_iou, True)


def fit_contour_ranker(
    photos: Path, rows: list[HandAnnotation], settings: ContourSettings, workers: int, seed: int
) -> tuple[RandomForestRegressor, int]:
    features, target_ious = [], []
    with Parallel(n_jobs=workers, return_as="generator") as parallel:
        for candidates in parallel(delayed(training_rows)(photos, row, settings) for row in rows):
            for vector, iou in candidates:
                features.append(vector)
                target_ious.append(iou)
    if not features:
        raise ValueError("The color mask produced no training candidates.")
    model = RandomForestRegressor(n_estimators=100, min_samples_leaf=8, random_state=seed, n_jobs=workers)
    model.fit(features, target_ious)
    model.set_params(n_jobs=1)
    return model, len(features)


def prediction_metrics(results: list[ContourPrediction]) -> dict[str, float | int]:
    ious = np.asarray([row.iou for row in results])
    best_available = np.asarray([row.best_available_iou for row in results])
    return {
        "mean_iou": float(ious.mean()),
        "fraction_iou_at_least_0_5": float((ious >= 0.5).mean()),
        "missed_detections": sum(not row.detected for row in results),
        "best_available_mean_iou": float(best_available.mean()),
        "best_available_fraction_iou_at_least_0_5": float((best_available >= 0.5).mean()),
    }


def write_predictions(output_path: Path, results: list[ContourPrediction]) -> None:
    with output_path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(["image_id", "x", "y", "w", "h", "iou", "best_available_iou", "detected"])
        writer.writerows((row.image_id, *row.box_xywh, row.iou, row.best_available_iou, row.detected) for row in results)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("dataset/track_a_data"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/track_a_color_contours"))
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("The number of workers must be positive.")

    seed = 42
    photos = args.data_dir / "photos/train"
    rows = list(read_annotations(args.data_dir / "train.csv"))
    train, test = split_by_person(rows, test_size=0.2, seed=seed)
    train_sample = Random(seed).sample(train, 10_000)
    test_sample = Random(seed).sample(test, 400)
    train_people = {row.user_id for row in train_sample}
    test_people = {row.user_id for row in test_sample}
    if train_people & test_people:
        raise ValueError("The training and local test samples contain the same people.")

    print(f"Extracting contours and fitting the ranker on {len(train_sample):,} training photos.", flush=True)
    model, training_contours = fit_contour_ranker(photos, train_sample, ContourSettings(), args.workers, seed)

    print(f"Scoring the same {len(test_sample):,} local test photos.", flush=True)
    start = perf_counter()
    results = [score_photo(photos, row, model) for row in test_sample]
    detection_seconds = perf_counter() - start
    metrics = {
        "seed": seed,
        "train_photos": len(train_sample),
        "train_people": len(train_people),
        "training_contours": training_contours,
        "local_test_photos": len(test_sample),
        "local_test_people": len(test_people),
        "shared_people": 0,
        **prediction_metrics(results),
        "detection_ms_per_image": 1000 * detection_seconds / len(results),
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, args.output_dir / "model.joblib")
    (args.output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    write_predictions(args.output_dir / "local_predictions.csv", results)
    print(f"Mean IoU {metrics['mean_iou']:.4f}. Share at IoU >= 0.5: {metrics['fraction_iou_at_least_0_5']:.2%}.")
    print(f"Model and local test results saved to {args.output_dir}")


if __name__ == "__main__":
    main()
