"""Train and evaluate the course's Track B pixel baseline."""

import argparse
import json
import random
from pathlib import Path
from typing import Any, Iterator

import joblib
import numpy as np
from numpy.typing import NDArray
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from ..shared.utils import measure_time
from ..shared.image_feature_extraction import extract_image_features
from ..shared.data import HandAnnotation, read_annotations, split_by_person


def _parse_arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("dataset/track_a_data"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/track_b"))
    parser.add_argument("--train-sample-size", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--test-split-percentage", type=float, default=0.2)
    args = parser.parse_args(argv)
    return args.data_dir, args.output_dir, args.train_sample_size, args.seed, args.test_split_percentage

def _split_annotations_by_person(annotations: Iterator[HandAnnotation], seed: int, test_size: float) -> tuple[list[HandAnnotation], list[HandAnnotation]]:
    train, test = split_by_person(annotations, test_size=test_size, seed=seed)
    train_users = {row.user_id for row in train}
    test_users = {row.user_id for row in test}
    shared_users = train_users & test_users
    if shared_users:
        raise ValueError("The training and local test splits contain the same people.")
    return train, test

def _train_test_split(annotations: Iterator[HandAnnotation], images_path: Path, seed: int, test_size: float, train_sample_size: int) -> tuple[NDArray[np.float32], list[str], NDArray[np.float32], list[str]]:
    """This splits the dataset into train and test. It also makes sure that dataset is first split by person. 
    Hence, all images from a person either goes to the training set or test set"""
    
    train, test, = _split_annotations_by_person(annotations, seed, test_size)
    
    # Randomly pick up train sample size from the train dataset of 65600 images
    train_sample = random.Random(seed).sample(train, train_sample_size)
    y_train = [row.gesture for row in train_sample]
    y_test = [row.gesture for row in test]
    
    print(f"Extracting features for {len(train_sample):,} training images.", flush=True)
    x_train = extract_image_features(images_path, train_sample)
    x_test = extract_image_features(images_path, test)
    return x_train, y_train, x_test, y_test
 
def _y_classes(annotations: Iterator[HandAnnotation]) -> list[str]:
    return sorted({row.gesture for row in annotations})

def _validate_train_and_test_dataset_to_contain_all_y_classes(y_train: NDArray[np.float32], y_test: NDArray[np.float32], y_classes):
    if set(y_train) != set(y_classes) or set(y_test) != set(y_classes):
        raise ValueError("Every gesture must appear in the training sample and local test split.")

@measure_time        
def _fit(pipeline: Pipeline, x_train: NDArray[np.float32], y_train: NDArray[np.float32]) -> tuple[Pipeline, float]:
    return pipeline.fit(x_train, y_train)
  
@measure_time        
def _predict(pipeline: Pipeline, x_test: NDArray[np.float32]) -> NDArray[np.str_]:
    return pipeline.predict(x_test)

def _save_model_as_artifacts(pipeline: Pipeline, output_dir: Path) -> None:
    joblib.dump(pipeline, output_dir / "model.joblib")
    
def _save_model_metrics_as_artifacts(metrics: dict[str, Any], output_dir: Path) -> None:    
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")

def _classify(annotations_path: Path, images_path: Path, seed: int, test_split_percentage: float, train_sample_size: int) -> tuple[Pipeline, dict[str, Any]]:
    """Build an end to end pipline to classify the hand gesture into one of the Y classes."""
    annotations = list(read_annotations(annotations_path))
    y_classes = _y_classes(annotations)
    
    x_train, y_train, x_test, y_test = _train_test_split(
        annotations = annotations, 
        images_path = images_path, 
        seed = seed, 
        test_size = test_split_percentage, 
        train_sample_size = train_sample_size)
    
    _validate_train_and_test_dataset_to_contain_all_y_classes(y_train, y_test, y_classes)
    
    pipeline = make_pipeline(StandardScaler(), SVC(kernel="rbf", C=4, gamma="scale"))
    pipeline, fit_seconds = _fit(pipeline, x_train, y_train)
    predictions, test_predict_seconds = _predict(pipeline, x_test)

    metrics = {
        "seed": seed,
        "test_split_percentage": test_split_percentage,
        "train_images_used": len(x_train),
        "local_test_images": len(x_test),
        "macro_f1": f1_score(y_test, predictions, labels=y_classes, average="macro"),
        "accuracy": accuracy_score(y_test, predictions),
        "class_metrics": classification_report(
            y_test, predictions, labels=y_classes, output_dict=True, zero_division=0
        ),
        "confusion_matrix_labels": y_classes,
        "confusion_matrix": confusion_matrix(y_test, predictions, labels=y_classes).tolist(),
        "fit_seconds": fit_seconds,
        "predict_ms_per_crop": 1000 * test_predict_seconds / len(x_test),
    }
    
    return pipeline, metrics
    
def main(argv=None) -> None:
    data_dir, output_dir, train_sample_size, seed, test_split_percentage = _parse_arguments(argv)
    
    pipeline, metrics = _classify(
        annotations_path = data_dir / "train.csv",
        images_path = data_dir / "photos/train",
        seed = seed,
        train_sample_size = train_sample_size, 
        test_split_percentage= test_split_percentage)

    print(f"Local test macro-F1: {metrics['macro_f1']:.4f}")
    print(f"Local test accuracy: {metrics['accuracy']:.4f}")
    print(f"Model and metrics saved to {output_dir}")
    
    output_dir.mkdir(parents=True, exist_ok=True)
    _save_model_metrics_as_artifacts(metrics, output_dir)
    _save_model_as_artifacts(pipeline, output_dir)

if __name__ == "__main__":
    main()
