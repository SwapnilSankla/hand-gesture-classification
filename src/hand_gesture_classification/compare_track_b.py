"""Compare classifier settings on shared, person-grouped Track B folds."""

import argparse
import json
from pathlib import Path
from random import Random

from joblib import parallel_config
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, LinearSVC

from .data import HandAnnotation, read_annotations, split_by_person
from .train_track_b import extract_features


def comparison_sample(
    csv_path: Path, seed: int
) -> tuple[list[HandAnnotation], list[tuple[np.ndarray, np.ndarray]]]:
    rows = list(read_annotations(csv_path))
    train, _ = split_by_person(rows, test_size=0.2, seed=seed)
    sample = Random(seed).sample(train, 10_000)
    labels = [row.sign for row in sample]
    people = [row.user_id for row in sample]
    splitter = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=seed)
    folds = list(splitter.split(sample, labels, groups=people))
    for fit, score in folds:
        if {people[index] for index in fit} & {people[index] for index in score}:
            raise ValueError("A person appears on both sides of a cross-validation fold.")
        if {labels[index] for index in fit} != set(labels) or {labels[index] for index in score} != set(labels):
            raise ValueError("A cross-validation fold is missing a gesture class.")
    return sample, folds


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("dataset/track_a_data"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/track_b_comparison"))
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("The number of jobs must be positive.")

    seed = 42
    sample, folds = comparison_sample(args.data_dir / "train.csv", seed)
    labels = [row.sign for row in sample]
    print(f"Extracting features for {len(sample):,} training photos.", flush=True)
    features = extract_features(args.data_dir / "photos/train", sample)
    classifiers = [
        ("Linear SVM", make_pipeline(StandardScaler(), LinearSVC(random_state=seed)),
         {"linearsvc__C": [0.001, 0.01, 0.1]}),
        ("RBF SVM", make_pipeline(StandardScaler(), SVC(kernel="rbf")),
         {"svc__C": [1, 4], "svc__gamma": ["scale", 0.0005]}),
        ("Random forest", make_pipeline(RandomForestClassifier(n_estimators=120, random_state=seed)),
         {"randomforestclassifier__max_depth": [20, None], "randomforestclassifier__min_samples_leaf": [1, 3]}),
        ("k-NN", make_pipeline(StandardScaler(), KNeighborsClassifier()),
         {"kneighborsclassifier__n_neighbors": [3, 7, 15], "kneighborsclassifier__weights": ["uniform", "distance"]}),
    ]
    results = []
    with parallel_config(backend="loky", inner_max_num_threads=1):
        for name, estimator, parameters in classifiers:
            print(f"Comparing {name} settings.", flush=True)
            search = GridSearchCV(
                estimator, parameters, cv=folds, n_jobs=args.jobs, refit=False,
                scoring={"macro_f1": "f1_macro", "accuracy": "accuracy"}, error_score="raise",
            )
            search.fit(features, labels)
            scores = search.cv_results_
            family = [
                {
                    "algorithm": name,
                    "parameters": {key.split("__", 1)[1]: value for key, value in settings.items()},
                    "mean_macro_f1": float(scores["mean_test_macro_f1"][index]),
                    "std_macro_f1": float(scores["std_test_macro_f1"][index]),
                    "mean_accuracy": float(scores["mean_test_accuracy"][index]),
                    "mean_fit_seconds": float(scores["mean_fit_time"][index]),
                }
                for index, settings in enumerate(scores["params"])
            ]
            best = max(family, key=lambda row: row["mean_macro_f1"])
            print(f"  Best macro-F1: {best['mean_macro_f1']:.4f} with {best['parameters']}", flush=True)
            results.extend(family)

    results.sort(key=lambda row: row["mean_macro_f1"], reverse=True)
    report = {"seed": seed, "training_photos": len(sample), "folds": len(folds), "results": results}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output = args.output_dir / "metrics.json"
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved comparison to {output}")


if __name__ == "__main__":
    main()
