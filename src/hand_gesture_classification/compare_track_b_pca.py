"""Measure PCA reductions on the person-grouped Track B folds."""

import argparse
import json
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed, parallel_config
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .classification import pixel_hog64_features
from .compare_track_b import comparison_sample
from .train_track_b import extract_features


COMPONENT_COUNTS = (512, 1024, 2048)


def score_fold(features: np.ndarray, labels: np.ndarray, fit: np.ndarray, score: np.ndarray) -> dict:
    scaler = StandardScaler().fit(features[fit])
    x_train = scaler.transform(features[fit])
    x_score = scaler.transform(features[score])
    y_train, y_score = labels[fit], labels[score]

    def measure(train_vectors: np.ndarray, score_vectors: np.ndarray, variance: float) -> dict:
        model = SVC(kernel="rbf", C=4, gamma="scale").fit(train_vectors, y_train)
        predictions = model.predict(score_vectors)
        return {
            "macro_f1": float(f1_score(y_score, predictions, average="macro")),
            "accuracy": float(accuracy_score(y_score, predictions)),
            "variance_retained": variance,
        }

    scores = {features.shape[1]: measure(x_train, x_score, 1.0)}
    # All three reductions use prefixes of the same training-fitted PCA basis.
    pca = PCA(n_components=max(COMPONENT_COUNTS), svd_solver="covariance_eigh").fit(x_train)
    train_components = pca.transform(x_train)
    score_components = pca.transform(x_score)
    for count in COMPONENT_COUNTS:
        scores[count] = measure(
            train_components[:, :count],
            score_components[:, :count],
            float(pca.explained_variance_ratio_[:count].sum()),
        )
    return scores


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("dataset/track_a_data"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/track_b_hog64_pca"))
    args = parser.parse_args()

    seed = 42
    sample, folds = comparison_sample(args.data_dir / "train.csv", seed)
    labels = np.asarray([row.sign for row in sample])
    print(f"Extracting features from {len(sample):,} original crops.", flush=True)
    features = extract_features(args.data_dir / "photos/train", sample, pixel_hog64_features)
    print(f"Scoring the uncompressed model and three PCA sizes across {len(folds)} folds.", flush=True)
    with parallel_config(backend="loky", inner_max_num_threads=1):
        fold_results = Parallel(n_jobs=len(folds))(
            delayed(score_fold)(features, labels, fit, score) for fit, score in folds
        )

    results = []
    for count in (features.shape[1], *COMPONENT_COUNTS):
        scores = [fold[count] for fold in fold_results]
        result = {
            "feature_count": count,
            "mean_macro_f1": float(np.mean([fold["macro_f1"] for fold in scores])),
            "mean_accuracy": float(np.mean([fold["accuracy"] for fold in scores])),
            "mean_variance_retained": float(np.mean([fold["variance_retained"] for fold in scores])),
            "fold_scores": scores,
        }
        results.append(result)
        print(f"{count:>4} features: macro-F1 {result['mean_macro_f1']:.4f}, accuracy {result['mean_accuracy']:.4f}")

    report = {"seed": seed, "training_photos": len(sample), "folds": len(folds), "results": results}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output = args.output_dir / "metrics.json"
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved PCA comparison to {output}")


if __name__ == "__main__":
    main()
