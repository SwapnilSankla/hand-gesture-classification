"""Measure small crop rotations and shifts on person-grouped Track B folds."""

import argparse
import json
from pathlib import Path
from random import Random

import numpy as np
from joblib import Parallel, delayed, parallel_config
from numpy.typing import NDArray
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .classification import pixel_hog64_features
from .compare_track_b import comparison_sample
from .data import HandAnnotation, load_hand_crop
from .train_track_b import extract_features


def augmented_features(
    photos: Path, rows: list[HandAnnotation], seed: int
) -> tuple[NDArray[np.float32], list[str]]:
    """Add one transformed view for a seeded quarter of the supplied training crops."""
    rng = Random(seed)
    views = rng.sample(rows, len(rows) // 4)
    features = []
    for row in views:
        crop = load_hand_crop(photos / f"{row.image_id}.jpg", row)
        angle = rng.uniform(-10, 10)
        shift = (rng.randint(-3, 3), rng.randint(-3, 3))
        features.append(pixel_hog64_features(crop, angle=angle, shift=shift))
    return np.stack(features), [row.sign for row in views]


def score_fold(
    photos: Path,
    sample: list[HandAnnotation],
    features: NDArray[np.float32],
    truth: np.ndarray,
    fit: np.ndarray,
    score: np.ndarray,
    seed: int,
    augment: bool,
) -> tuple[np.ndarray, int]:
    model = make_pipeline(StandardScaler(), SVC(kernel="rbf", C=4, gamma="scale"))
    x_train, y_train = features[fit], truth[fit]
    if augment:
        views, view_labels = augmented_features(photos, [sample[index] for index in fit], seed)
        x_train = np.concatenate((x_train, views))
        y_train = np.concatenate((y_train, view_labels))
    predictions = model.fit(x_train, y_train).predict(features[score])
    return predictions, len(y_train) - len(fit)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("dataset/track_a_data"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/track_b_hog64_augmentation"))
    args = parser.parse_args()

    seed = 42
    photos = args.data_dir / "photos/train"
    sample, folds = comparison_sample(args.data_dir / "train.csv", seed)
    truth = np.asarray([row.sign for row in sample])
    labels = sorted(set(truth))
    one, two_up = labels.index("one"), labels.index("two_up")
    print(f"Extracting features for {len(sample):,} original crops.", flush=True)
    features = extract_features(photos, sample, pixel_hog64_features)
    results = []
    with parallel_config(backend="loky", inner_max_num_threads=1):
        for augment in (False, True):
            name = "Rotations and shifts" if augment else "Original crops"
            print(f"Scoring {name} across {len(folds)} folds.", flush=True)
            fold_results = Parallel(n_jobs=len(folds))(
                delayed(score_fold)(photos, sample, features, truth, fit, score, seed + index, augment)
                for index, (fit, score) in enumerate(folds)
            )
            predicted = np.empty_like(truth)
            fold_f1, fold_accuracy, view_counts = [], [], []
            for (_, score), (predictions, views) in zip(folds, fold_results, strict=True):
                predicted[score] = predictions
                fold_f1.append(f1_score(truth[score], predictions, average="macro"))
                fold_accuracy.append(accuracy_score(truth[score], predictions))
                view_counts.append(views)
            matrix = confusion_matrix(truth, predicted, labels=labels)
            results.append({
                "training_crops": name,
                "extra_views_per_fold": view_counts,
                "mean_macro_f1": float(np.mean(fold_f1)),
                "mean_accuracy": float(np.mean(fold_accuracy)),
                "fold_macro_f1": fold_f1,
                "fold_accuracy": fold_accuracy,
                "one_two_up_errors": int(matrix[one, two_up] + matrix[two_up, one]),
                "confusion_matrix": matrix.tolist(),
            })
            print(f"  Macro-F1: {np.mean(fold_f1):.4f}  Accuracy: {np.mean(fold_accuracy):.4f}", flush=True)

    report = {"seed": seed, "training_photos": len(sample), "folds": len(folds), "labels": labels, "results": results}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output = args.output_dir / "metrics.json"
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved augmentation comparison to {output}")


if __name__ == "__main__":
    main()
