"""Train and evaluate the course's Track B pixel baseline."""

import argparse
import json
import random
from collections.abc import Callable
from math import isfinite
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
from numpy.typing import NDArray
from PIL import Image
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .classification import pixel_features, pixel_hog_features, pixel_hog64_features
from .data import HandAnnotation, load_hand_crop, read_annotations, split_by_person


def extract_features(
    photos: Path,
    annotations: list[HandAnnotation],
    extract: Callable[[Image.Image], NDArray[np.float32]] = pixel_features,
) -> NDArray[np.float32]:
    return np.stack([
        extract(load_hand_crop(photos / f"{row.image_id}.jpg", row))
        for row in annotations
    ])


def main() -> None:
    feature_extractors = {
        "pixels": pixel_features,
        "pixels-hog": pixel_hog_features,
        "pixels-hog64": pixel_hog64_features,
    }
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("dataset/track_a_data"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/track_b_baseline"))
    parser.add_argument("--train-photos", type=int, default=10_000, help="Use 0 for the entire training split.")
    parser.add_argument("--c", type=float, default=1.0, help="Regularization parameter for the RBF SVM.")
    parser.add_argument("--features", choices=feature_extractors, default="pixels")
    parser.add_argument("--pca-components", type=int, default=0, help="Use 0 to keep all input features.")
    args = parser.parse_args()
    if not isfinite(args.c) or args.c <= 0:
        parser.error("C must be a positive, finite number.")
    if args.pca_components < 0:
        parser.error("The PCA component count must be nonnegative.")

    seed = 42
    test_size = 0.2
    annotations = list(read_annotations(args.data_dir / "train.csv"))
    train, test = split_by_person(annotations, test_size=test_size, seed=seed)
    train_users = {row.user_id for row in train}
    test_users = {row.user_id for row in test}
    shared_users = train_users & test_users
    if shared_users:
        raise ValueError("The training and local test splits contain the same people.")

    labels = sorted({row.sign for row in annotations})
    if not 0 <= args.train_photos <= len(train):
        parser.error(f"Training count must be between 0 and {len(train):,}.")
    train_sample = random.Random(seed).sample(train, args.train_photos) if args.train_photos else train
    y_train = [row.sign for row in train_sample]
    y_test = [row.sign for row in test]
    if set(y_train) != set(labels) or set(y_test) != set(labels):
        raise ValueError("Every gesture must appear in the training sample and local test split.")

    photos = args.data_dir / "photos/train"
    extract = feature_extractors[args.features]
    print(f"Extracting features for {len(train_sample):,} training photos.", flush=True)
    x_train = extract_features(photos, train_sample, extract)
    if args.pca_components > min(x_train.shape):
        parser.error("The PCA component count must fit the training feature matrix.")
    preprocessing = [StandardScaler()]
    if args.pca_components:
        preprocessing.append(PCA(n_components=args.pca_components, svd_solver="covariance_eigh"))
    model = make_pipeline(*preprocessing, SVC(kernel="rbf", C=args.c, gamma="scale"))
    print(f"Fitting the Track B RBF SVM with C={args.c:g}.", flush=True)
    start = perf_counter()
    model.fit(x_train, y_train)
    fit_seconds = perf_counter() - start

    print(f"Preparing {len(test):,} local test photos.", flush=True)
    start = perf_counter()
    x_test = extract_features(photos, test, extract)
    test_feature_seconds = perf_counter() - start
    print("Scoring the local test split.", flush=True)
    start = perf_counter()
    predictions = model.predict(x_test)
    predict_seconds = perf_counter() - start

    metrics = {
        "seed": seed,
        "test_person_fraction": test_size,
        "train_people": len(train_users),
        "train_photos_available": len(train),
        "train_photos_used": len(train_sample),
        "svc_c": args.c,
        "svc_gamma": "scale",
        "features": args.features,
        "feature_count": x_train.shape[1],
        "pca_components": args.pca_components,
        "svm_input_count": model.named_steps["svc"].n_features_in_,
        "local_test_people": len(test_users),
        "local_test_photos": len(test),
        "shared_people": len(shared_users),
        "macro_f1": f1_score(y_test, predictions, labels=labels, average="macro"),
        "accuracy": accuracy_score(y_test, predictions),
        "class_metrics": classification_report(
            y_test, predictions, labels=labels, output_dict=True, zero_division=0
        ),
        "confusion_matrix_labels": labels,
        "confusion_matrix": confusion_matrix(y_test, predictions, labels=labels).tolist(),
        "fit_seconds": fit_seconds,
        "test_feature_seconds": test_feature_seconds,
        "predict_ms_per_crop": 1000 * predict_seconds / len(test),
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, args.output_dir / "model.joblib")
    (args.output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(f"Local test macro-F1: {metrics['macro_f1']:.4f}")
    print(f"Local test accuracy: {metrics['accuracy']:.4f}")
    print(f"Model and metrics saved to {args.output_dir}")


if __name__ == "__main__":
    main()
