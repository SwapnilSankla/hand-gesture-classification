"""Compare finer HOG and finger-edge spacing on the established Track B folds."""

import argparse
import csv
import json
from functools import partial
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed, parallel_config
from PIL import Image, ImageOps
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .classification import grayscale_crop, grayscale_pixels, hog_features
from .compare_track_b import comparison_sample
from .compare_track_b_detector_crops import detector_training_rows
from .data import load_hand_crop, read_annotations, split_by_person
from .pipeline import crop_hand
from .train_track_a import image_path
from .train_track_a_full import SEED, save_json


ARMS = ("pixels_hog64", "pixels_hog64_spacing", "pixels_hog96")
CONFUSIONS = (("one", "two_up"), ("peace", "two_up"))


def finger_spacing(gray):
    """Summarize opposite edges across multiple finger widths and tilts."""
    gray = np.asarray(gray, dtype=np.float32) / 255
    dy, dx = np.gradient(gray)
    values = []
    # Parallel finger sides have opposite gradient signs. Evaluate across the
    # sides at several inclinations, then summarize by vertical hand region.
    for slope in (-0.5, 0.0, 0.5):
        edge = (dx + slope * dy) / np.sqrt(1 + slope**2)
        for width in (2, 4, 6, 8, 12, 16):
            shift = round(width * slope)
            left = edge[8:56, :-width]
            right = edge[8 + shift:56 + shift, width:]
            opposite = np.sqrt(np.maximum(-left * right, 0))
            strength = (np.abs(left) + np.abs(right)) / 2
            for segment in np.array_split(np.arange(len(left)), 4):
                rows = slice(segment[0], segment[-1] + 1)
                values.append(opposite[rows].sum() / max(strength[rows].sum(), 1e-6))
                values.append(opposite[rows].mean())
    return np.asarray(values, dtype=np.float32)


def representations(crop):
    gray64 = grayscale_crop(crop, size=64)
    pixels = grayscale_pixels(gray64.resize((28, 28), Image.Resampling.BILINEAR))
    original = np.concatenate((pixels, hog_features(gray64, cell_size=8)))
    gray96 = ImageOps.pad(crop, (96, 96), Image.Resampling.BILINEAR, color=0).convert("L")
    return original, np.concatenate((original, finger_spacing(gray64))), np.concatenate((
        pixels, hog_features(gray96, cell_size=8),
    ))


def photo_features(photos, row, boxes):
    annotated = representations(load_hand_crop(image_path(photos, row), row))
    extra = []
    if len(boxes):
        with Image.open(image_path(photos, row)) as photo:
            extra = [representations(crop_hand(photo, box)) for box in boxes]
    return annotated, extra


def fit_fold(x, truth, fit, score, extra, owners, extra_weights):
    include = np.isin(owners, fit)
    training = np.concatenate((x[fit], extra[include]))
    labels = np.r_[truth[fit], truth[owners[include]]]
    weights = np.r_[np.ones(len(fit)), extra_weights[include]]
    model = make_pipeline(StandardScaler(), SVC(kernel="rbf", C=4, gamma="scale", cache_size=512))
    model.fit(training, labels, standardscaler__sample_weight=weights, svc__sample_weight=weights)
    return model.predict(x[score]), int(include.sum())


def pair_counts(truth, prediction):
    return {
        f"{a}_vs_{b}": int((((truth == a) & (prediction == b)) | ((truth == b) & (prediction == a))).sum())
        for a, b in CONFUSIONS
    }


def summarize(truth, predictions, folds, results):
    accuracy = [accuracy_score(truth[score], predictions[score]) for _, score in folds]
    f1 = [f1_score(truth[score], predictions[score], average="macro") for _, score in folds]
    return {
        "mean_accuracy": float(np.mean(accuracy)), "mean_macro_f1": float(np.mean(f1)),
        "fold_accuracy": accuracy, "fold_macro_f1": f1,
        "detector_crops_per_fit": [count for _, count in results], **pair_counts(truth, predictions),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("dataset/track_a_data"))
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    root = args.output_dir or args.artifacts / "track_b_finger_features"
    root.mkdir(parents=True, exist_ok=True)
    sample, folds = comparison_sample(args.data_dir / "train.csv", SEED)
    # The detector crop helper verifies source identities and IoUs. Supply the
    # original Track B training split before taking this experiment's subset.
    full_train, _ = split_by_person(list(read_annotations(args.data_dir / "train.csv")), test_size=.2, seed=SEED)
    detector_rows, _, boxes = detector_training_rows(args, full_train)
    by_id = {row.image_id: group for row, group in zip(detector_rows, boxes, strict=True) if len(group)}
    input_rows = [by_id.get(row.image_id, ()) for row in sample]
    truth = np.asarray([row.sign for row in sample])
    people = np.asarray([row.user_id for row in sample])
    counts = np.asarray([len(group) for group in input_rows])
    owners = np.repeat(np.arange(len(sample)), counts)
    extra_weights = np.repeat(1 / np.maximum(counts, 1), counts)
    if not len(owners):
        raise ValueError("The comparison sample includes no person-held-out detector crops.")
    output = {}
    predictions = {}
    photos = args.data_dir / "photos/train"
    print(f"Preparing {len(sample):,} annotated crops and {len(owners):,} detector crops.", flush=True)
    with parallel_config(backend="loky", inner_max_num_threads=1):
        features = Parallel(n_jobs=args.workers)(
            delayed(photo_features)(photos, row, candidates)
            for row, candidates in zip(sample, input_rows, strict=True)
        )
        for arm, label in enumerate(ARMS):
            x = np.stack([original[arm] for original, _ in features])
            extra = np.stack([crop[arm] for _, crops in features for crop in crops])
            for fit, score in folds:
                detector_people = people[owners[np.isin(owners, fit)]]
                if set(detector_people) & set(people[score]):
                    raise ValueError("A detector crop from a held-out person was included in a fold fit.")
            print(f"Scoring {label} across {len(folds)} folds.", flush=True)
            results = Parallel(n_jobs=min(args.workers, len(folds)))(
                delayed(fit_fold)(x, truth, fit, score, extra, owners, extra_weights) for fit, score in folds
            )
            prediction = np.empty_like(truth)
            for (_, score), (guess, _) in zip(folds, results, strict=True):
                prediction[score] = guess
            output[label] = {"feature_count": x.shape[1], **summarize(truth, prediction, folds, results)}
            predictions[label] = prediction
            print(json.dumps(output[label]), flush=True)
    folds_by_row = np.empty(len(sample), dtype=int)
    for i, (_, score) in enumerate(folds, start=1):
        folds_by_row[score] = i
    temporary = root / "predictions.csv.tmp"
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("image_id", "user_id", "fold", "truth", *ARMS))
        writer.writerows(
            (row.image_id, row.user_id, fold, row.sign, *guesses)
            for row, fold, *guesses in zip(sample, folds_by_row, *(predictions[arm] for arm in ARMS), strict=True)
        )
    temporary.replace(root / "predictions.csv")
    save_json(root / "metrics.json", {"training_sample_photos": len(sample), "extra_crops": len(owners), "results": output})


if __name__ == "__main__":
    main()
