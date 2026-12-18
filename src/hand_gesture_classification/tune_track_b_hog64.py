"""Tune the RBF SVM on the 64 × 64 HOG Track B representation."""

import argparse
import json
from pathlib import Path

from joblib import parallel_config
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .classification import pixel_hog64_features
from .compare_track_b import comparison_sample
from .train_track_b import extract_features


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("dataset/track_a_data"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/track_b_hog64_tuning"))
    parser.add_argument("--jobs", type=int, default=6)
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("The number of jobs must be positive.")

    seed = 42
    sample, folds = comparison_sample(args.data_dir / "train.csv", seed)
    print(f"Extracting pixels and 64 × 64 HOG from {len(sample):,} crops.", flush=True)
    features = extract_features(args.data_dir / "photos/train", sample, pixel_hog64_features)
    labels = [row.sign for row in sample]
    grid = {"svc__C": [2, 4, 8, 16], "svc__gamma": ["scale", 0.0002, 0.0008]}
    search = GridSearchCV(
        make_pipeline(StandardScaler(), SVC(kernel="rbf")),
        grid,
        cv=folds,
        n_jobs=args.jobs,
        scoring={"macro_f1": "f1_macro", "accuracy": "accuracy"},
        refit=False,
        error_score="raise",
    )
    print(f"Scoring 12 parameter combinations across {len(folds)} folds.", flush=True)
    with parallel_config(backend="loky", inner_max_num_threads=1):
        search.fit(features, labels)

    scores = search.cv_results_
    results = []
    for index, params in enumerate(scores["params"]):
        results.append({
            "c": params["svc__C"],
            "gamma": params["svc__gamma"],
            "mean_macro_f1": float(scores["mean_test_macro_f1"][index]),
            "mean_accuracy": float(scores["mean_test_accuracy"][index]),
            "fold_macro_f1": [float(scores[f"split{fold}_test_macro_f1"][index]) for fold in range(len(folds))],
            "fold_accuracy": [float(scores[f"split{fold}_test_accuracy"][index]) for fold in range(len(folds))],
        })
    results.sort(key=lambda row: row["mean_macro_f1"], reverse=True)

    report = {"seed": seed, "training_photos": len(sample), "folds": len(folds), "feature_count": features.shape[1], "results": results}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output = args.output_dir / "metrics.json"
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    best = results[0]
    print(f"Best macro-F1: {best['mean_macro_f1']:.4f} at C={best['c']}, gamma={best['gamma']}.")
    print(f"Saved tuning results to {output}")


if __name__ == "__main__":
    main()
