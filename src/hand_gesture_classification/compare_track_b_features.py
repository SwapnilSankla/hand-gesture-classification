"""Compare pixels and HOG on the same Track B images and folds."""

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
from joblib import parallel_config
from PIL import Image
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .classification import grayscale_crop, grayscale_pixels, hog_features
from .compare_track_b import comparison_sample
from .data import load_hand_crop


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("dataset/track_a_data"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/track_b_features"))
    parser.add_argument("--compare-hog-resolution", action="store_true", help="Compare 28 and 64 pixel HOG inputs.")
    args = parser.parse_args()

    seed = 42
    sample, folds = comparison_sample(args.data_dir / "train.csv", seed)
    truth = np.asarray([row.sign for row in sample])
    labels = sorted(set(truth))
    label_index = {label: index for index, label in enumerate(labels)}
    pairs = list(combinations(("one", "peace", "two_up"), 2))

    print(f"Extracting pixel and HOG features from {len(sample):,} crops.", flush=True)
    photos = args.data_dir / "photos/train"
    raw_pixels = []
    gradients = []
    hog_64_coarse = []
    hog_64_fine = []
    for row in sample:
        crop = load_hand_crop(photos / f"{row.image_id}.jpg", row)
        grayscale_64 = grayscale_crop(crop, size=64)
        grayscale = grayscale_64.resize((28, 28), Image.Resampling.BILINEAR)
        raw_pixels.append(grayscale_pixels(grayscale))
        gradients.append(hog_features(grayscale))
        if args.compare_hog_resolution:
            hog_64_coarse.append(hog_features(grayscale_64, cell_size=16))
            hog_64_fine.append(hog_features(grayscale_64, cell_size=8))

    pixels = np.stack(raw_pixels)
    hog = np.stack(gradients)
    if args.compare_hog_resolution:
        representations = {
            "Pixels + HOG 28 (4 x 4 cells)": np.hstack((pixels, hog)),
            "Pixels + HOG 64 (4 x 4 cells)": np.hstack((pixels, np.stack(hog_64_coarse))),
            "Pixels + HOG 64 (8 x 8 cells)": np.hstack((pixels, np.stack(hog_64_fine))),
        }
    else:
        representations = {"Pixels": pixels, "HOG": hog, "Pixels + HOG": np.hstack((pixels, hog))}
    results = []
    model = make_pipeline(StandardScaler(), SVC(kernel="rbf", C=4, gamma="scale"))
    with parallel_config(backend="loky", inner_max_num_threads=1):
        for name, features in representations.items():
            print(f"Scoring {name} across {len(folds)} folds.", flush=True)
            predicted = cross_val_predict(model, features, truth, cv=folds, n_jobs=len(folds))
            fold_f1 = [f1_score(truth[test], predicted[test], average="macro") for _, test in folds]
            fold_accuracy = [accuracy_score(truth[test], predicted[test]) for _, test in folds]
            matrix = confusion_matrix(truth, predicted, labels=labels)
            confusions = {}
            for first, second in pairs:
                i, j = label_index[first], label_index[second]
                confusions[f"{first} / {second}"] = int(matrix[i, j] + matrix[j, i])
            results.append({
                "representation": name,
                "feature_count": features.shape[1],
                "mean_macro_f1": float(np.mean(fold_f1)),
                "mean_accuracy": float(np.mean(fold_accuracy)),
                "fold_macro_f1": fold_f1,
                "fold_accuracy": fold_accuracy,
                "target_confusions": confusions,
                "confusion_matrix": matrix.tolist(),
            })
            print(f"  Macro-F1: {np.mean(fold_f1):.4f}  Accuracy: {np.mean(fold_accuracy):.4f}", flush=True)

    report = {"seed": seed, "training_photos": len(sample), "folds": len(folds), "labels": labels, "results": results}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output = args.output_dir / "metrics.json"
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved feature comparison to {output}")


if __name__ == "__main__":
    main()
