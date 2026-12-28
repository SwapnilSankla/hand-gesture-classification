"""Train and evaluate an RBF SVM on annotated hand crops."""

import argparse
from functools import partial
from pathlib import Path
from random import Random

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.svm import SVC

from ..shared.data import read_annotations, split_by_person
from ..shared.runs import open_run
from ..shared.utils import measure_time
from .features import SPACING_FEATURES, extract_image_features


SPACING_WEIGHT = 1.5


def build_classifier(feature_count: int) -> Pipeline:
    """Apply the spacing weight after standardization and save it with the classifier."""
    weights = np.ones(feature_count, dtype=np.float64)
    weights[SPACING_FEATURES] = SPACING_WEIGHT
    return Pipeline(
        [
            ("standardscaler", StandardScaler()),
            ("featuregroups", FunctionTransformer(partial(np.multiply, weights))),
            ("svc", SVC(kernel="rbf", C=4, gamma="scale")),
        ]
    )


def train(run, annotations_path, images, *, seed, test_split_percentage, train_sample_size):
    annotations = list(read_annotations(annotations_path))
    train_pool, test = split_by_person(annotations, test_size=test_split_percentage, seed=seed)
    if train_sample_size > len(train_pool):
        raise ValueError(f"Requested {train_sample_size:,} training photos, but only {len(train_pool):,} are available.")
    train_rows = Random(seed).sample(train_pool, train_sample_size)
    labels = sorted({row.gesture for row in annotations})
    y_train, y_test = [row.gesture for row in train_rows], [row.gesture for row in test]
    if set(y_train) != set(labels) or set(y_test) != set(labels):
        raise ValueError("Every gesture must appear in the training sample and local test split.")
    run.record_split("local", train=train_rows, test=test)

    print(f"Extracting features for {len(train_rows):,} training images.", flush=True)
    x_train = run.checkpoint("train-features", extract_image_features, images, train_rows)
    x_test = run.checkpoint("test-features", extract_image_features, images, test)
    pipeline = build_classifier(x_train.shape[1])
    model, fit_seconds = run.checkpoint("classifier", measure_time(pipeline.fit), x_train, y_train)
    predictions, predict_seconds = measure_time(model.predict)(x_test)
    return model, {
        "seed": seed,
        "test_split_percentage": test_split_percentage,
        "train_images_used": len(train_rows),
        "local_test_images": len(test),
        "spacing_feature_weight": SPACING_WEIGHT,
        "macro_f1": f1_score(y_test, predictions, labels=labels, average="macro"),
        "accuracy": accuracy_score(y_test, predictions),
        "class_metrics": classification_report(y_test, predictions, labels=labels, output_dict=True, zero_division=0),
        "confusion_matrix_labels": labels,
        "confusion_matrix": confusion_matrix(y_test, predictions, labels=labels).tolist(),
        "fit_seconds": fit_seconds,
        "predict_ms_per_crop": 1000 * predict_seconds / len(test),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("dataset/track_a_data"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/track_b"))
    parser.add_argument("--train-sample-size", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--test-split-percentage", type=float, default=0.2)
    args = parser.parse_args(argv)
    if args.train_sample_size < 1 or not 0 < args.test_split_percentage < 1:
        parser.error("Training sample size must be positive and test split must be between 0 and 1.")
    settings = {key: getattr(args, key) for key in ("seed", "test_split_percentage", "train_sample_size")}
    annotations = args.data_dir / "train.csv"
    try:
        with open_run(args.output_dir, "b", annotations, settings) as run:
            if run.complete:
                metrics = run.metrics()
            else:
                model, metrics = train(run, annotations, args.data_dir / "photos/train", **settings)
                run.finish(model, metrics)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")

    print(f"Local test macro-F1: {metrics['macro_f1']:.4f}")
    print(f"Local test accuracy: {metrics['accuracy']:.4f}")
    print(f"Model and metrics saved to {args.output_dir}")


if __name__ == "__main__":
    main()
