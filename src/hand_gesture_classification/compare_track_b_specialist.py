"""Evaluate a second-stage SVM for ambiguous Track B gesture predictions."""

import argparse
import csv
import fcntl
import json
from pathlib import Path

import joblib
import numpy as np
from joblib import Parallel, delayed, parallel_config
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .compare_track_a_refined_crops import read_arrays
from .compare_track_a_rerankers import mean_gain_interval
from .compare_track_b import comparison_sample
from .compare_track_b_detector_crops import detector_training_rows, read_scores
from .compare_track_b_finger_features import pair_counts
from .data import read_annotations, split_by_person
from .rerank_track_a_rectangles import load_predictions
from .train_track_a_full import SEED, SHARD_PHOTOS, save_json, save_model


SPECIALTY = ("one", "two_up", "peace", "rock")
THRESHOLDS = (0.0, .025, .05, .10, .20, .5, .85, 1.0, 1.10, 1.25, 1.50, 2.0)


def fit_svm(features, labels, weights):
    model = make_pipeline(StandardScaler(), SVC(kernel="rbf", C=4, gamma="scale", cache_size=512))
    return model.fit(features, labels, standardscaler__sample_weight=weights, svc__sample_weight=weights)


def read_cached_subset(directory, mask):
    shards = []
    for start in range(0, len(mask), SHARD_PHOTOS):
        use = mask[start:start + SHARD_PHOTOS]
        if use.any():
            with np.load(directory / f"{start:06d}.npz") as data:
                if len(data["features"]) != len(use):
                    raise ValueError("Cached annotated features use a different training split.")
                shards.append(data["features"][use])
    return np.concatenate(shards)


def trained_pair(x, labels, fit, extra, owners, extra_weights):
    add = np.isin(owners, fit)
    features = np.concatenate((x[fit], extra[add]))
    truth = np.r_[labels[fit], labels[owners[add]]]
    weights = np.r_[np.ones(len(fit)), extra_weights[add]]
    mask = np.isin(truth, SPECIALTY)
    return fit_svm(features, truth, weights), fit_svm(features[mask], truth[mask], weights[mask])


def suggestions(base, specialist, features, initial):
    proposal = initial.copy()
    gap = np.full(len(initial), np.inf)
    eligible = np.flatnonzero(np.isin(initial, SPECIALTY))
    if not len(eligible):
        return proposal, gap
    decision = base.decision_function(features[eligible])
    first, second = np.argsort(-decision, axis=1, kind="stable")[:, :2].T
    runner_up = base.classes_[second]
    consistent = (base.classes_[first] == initial[eligible]) & np.isin(runner_up, SPECIALTY)
    rows = np.flatnonzero(consistent)
    if len(rows):
        preferred = specialist.predict(features[eligible[rows]])
        switches = rows[preferred == runner_up[rows]]
        indexes = eligible[switches]
        proposal[indexes] = runner_up[switches]
        gap[indexes] = decision[switches, first[switches]] - decision[switches, second[switches]]
    return proposal, gap


def apply_threshold(base, proposal, gap, threshold):
    if threshold == 0:
        return base.copy()
    return np.where(gap <= threshold, proposal, base)


def metrics(truth, predicted, classes):
    return {
        "accuracy": accuracy_score(truth, predicted),
        "macro_f1": f1_score(truth, predicted, labels=classes, average="macro", zero_division=0),
        **pair_counts(truth, predicted),
    }


def fold_trial(index, x, labels, people, fit, score, extra, owners, extra_weights):
    inner_fit, inner_check = next(GroupShuffleSplit(n_splits=1, test_size=.30, random_state=SEED + index)
                                  .split(x[fit], labels[fit], groups=people[fit]))
    inside, check = fit[inner_fit], fit[inner_check]
    inner_base, inner_specialist = trained_pair(x, labels, inside, extra, owners, extra_weights)
    original = inner_base.predict(x[check])
    proposal, gap = suggestions(inner_base, inner_specialist, x[check], original)
    inner_counts = np.asarray([
        (apply_threshold(original, proposal, gap, threshold) == labels[check]).sum() for threshold in THRESHOLDS
    ])
    chosen = THRESHOLDS[int(inner_counts.argmax())]
    base, specialist = trained_pair(x, labels, fit, extra, owners, extra_weights)
    original = base.predict(x[score])
    proposal, gap = suggestions(base, specialist, x[score], original)
    updated = apply_threshold(original, proposal, gap, chosen)
    print(f"Fold {index + 1}: margin {chosen:g}, {int((updated != original).sum())} changes.", flush=True)
    return original, updated, chosen, inner_counts


def fit_full(root, annotated, x_extra, y_extra, w_extra, train):
    path = root / "specialist.joblib"
    if path.is_file():
        return joblib.load(path)
    labels = np.asarray([row.sign for row in train])
    mask = np.isin(labels, SPECIALTY)
    extra_mask = np.isin(y_extra, SPECIALTY)
    x = np.concatenate((read_cached_subset(annotated, mask), x_extra[extra_mask]))
    y = np.r_[labels[mask], y_extra[extra_mask]]
    weights = np.r_[np.ones(mask.sum()), w_extra[extra_mask]]
    print(f"Fitting the final specialist on {len(y):,} crops across four gestures.", flush=True)
    fitted = fit_svm(x, y, weights)
    save_model(path, fitted)
    return fitted


def write_test(root, name, checkpoint, rows, base, specialist, threshold, workers):
    labels = np.asarray([row.sign for row in rows])
    saved = read_scores(checkpoint / f"{name}_predictions.csv", rows)
    original = np.asarray([row["mixed"] for row in saved])
    files = sorted((checkpoint / name).glob("*.npz"))
    if len(files) != (len(rows) + SHARD_PHOTOS - 1) // SHARD_PHOTOS:
        raise ValueError(f"The {name} feature cache is incomplete.")

    def score_batch(start, path):
        first = original[start:start + SHARD_PHOTOS]
        if not np.isin(first, SPECIALTY).any():
            return first
        with np.load(path) as data:
            features = data["features"]
        proposal, gap = suggestions(base, specialist, features, first)
        return apply_threshold(first, proposal, gap, threshold)

    print(f"Scoring the specialist on {len(rows):,} {name} photos.", flush=True)
    chosen = np.concatenate(Parallel(n_jobs=workers, prefer="threads")(
        delayed(score_batch)(start, path) for start, path in zip(range(0, len(rows), SHARD_PHOTOS), files, strict=True)
    ))
    delta = (chosen == labels).astype(int) - (original == labels)
    temporary = root / f"{name}_predictions.csv.tmp"
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("image_id", "user_id", "truth", "baseline", "specialist"))
        writer.writerows((row.image_id, row.user_id, row.sign, old, new)
                         for row, old, new in zip(rows, original, chosen, strict=True))
    temporary.replace(root / f"{name}_predictions.csv")
    return {
        "photos": len(rows), "baseline": metrics(labels, original, base.classes_),
        "specialist": metrics(labels, chosen, base.classes_),
        "newly_correct": int((delta > 0).sum()), "newly_wrong": int((delta < 0).sum()),
        "accuracy_gain_ci_95_by_user": mean_gain_interval(delta, [row.user_id for row in rows], SEED),
    }


def run(args, root):
    source = args.artifacts / "track_b_detector_crops_spacing"
    path = args.data_dir / "train.csv"
    train, test = split_by_person(list(read_annotations(path)), test_size=.2, seed=SEED)
    sample, folds = comparison_sample(path, SEED)
    detector_rows, _, boxes = detector_training_rows(args, train)
    with (source / "fit.json").open() as stream:
        reference = json.load(stream)
    y_extra = read_arrays(sorted((source / "detected_train").glob("*.npz")), "labels")
    x_extra = read_arrays(sorted((source / "detected_train").glob("*.npz")), "features")
    w_extra = read_arrays(sorted((source / "detected_train").glob("*.npz")), "weights")
    if (len(train), len(x_extra)) != (reference["annotated_training_crops"], reference["detector_training_crops"]):
        raise ValueError("Training crop counts differ from the existing spacing checkpoint.")
    extra_ids = np.repeat([row.image_id for row in detector_rows], [len(group) for group in boxes])
    expected = np.repeat([row.sign for row in detector_rows], [len(group) for group in boxes])
    np.testing.assert_array_equal(y_extra, expected)

    indexes = {row.image_id: i for i, row in enumerate(sample)}
    keep = np.asarray([row.image_id in indexes for row in train])
    x = read_cached_subset(source / "annotated_train", keep)
    x_order = np.asarray([indexes[row.image_id] for row, use in zip(train, keep, strict=True) if use])
    x = x[np.argsort(x_order)]
    add = np.isin(extra_ids, list(indexes))
    owners = np.asarray([indexes[image_id] for image_id in extra_ids[add]])
    order = np.argsort(owners, kind="stable")
    fold_crops, fold_weights, owners = x_extra[add][order], w_extra[add][order], owners[order]
    labels = np.asarray([row.sign for row in sample])
    people = np.asarray([row.user_id for row in sample])
    print("Fitting and tuning the specialist in three person-grouped folds.", flush=True)
    with parallel_config(backend="loky", inner_max_num_threads=1):
        outputs = Parallel(n_jobs=min(args.workers, len(folds)))(
            delayed(fold_trial)(i, x, labels, people, fit, score, fold_crops, owners, fold_weights)
            for i, (fit, score) in enumerate(folds)
        )
    classes = np.unique(labels)
    fold_baseline, fold_updated, inner_counts = [], [], []
    for (_, score), (before, after, _, counts) in zip(folds, outputs, strict=True):
        fold_baseline.append(metrics(labels[score], before, classes))
        fold_updated.append(metrics(labels[score], after, classes))
        inner_counts.append(counts)
    locked = THRESHOLDS[int(np.sum(inner_counts, axis=0).argmax())]
    fold_report = {
        "baseline": fold_baseline, "specialist": fold_updated,
        "fold_thresholds": [result[2] for result in outputs], "locked_threshold": locked,
    }
    for variant in ("baseline", "specialist"):
        fold_report[f"{variant}_mean"] = {
            metric: float(np.mean([row[metric] for row in fold_report[variant]]))
            for metric in ("accuracy", "macro_f1")
        }
    spacing_metrics = json.loads((args.artifacts / "track_b_finger_features/metrics.json").read_text())
    np.testing.assert_allclose(
        [fold_report["baseline_mean"]["accuracy"], fold_report["baseline_mean"]["macro_f1"]],
        [spacing_metrics["results"]["pixels_hog64_spacing"][key] for key in ("mean_accuracy", "mean_macro_f1")],
        rtol=0, atol=1e-12,
    )
    save_json(root / "fold_metrics.json", fold_report)
    print(json.dumps(fold_report, indent=2), flush=True)
    if locked == 0 or fold_report["specialist_mean"]["accuracy"] <= fold_report["baseline_mean"]["accuracy"]:
        print("The specialist did not improve mean fold accuracy with the nested selection. Keeping the current classifier.", flush=True)
        return

    specialist = fit_full(root, source / "annotated_train", x_extra, y_extra, w_extra, train)
    base = joblib.load(source / "model.joblib", mmap_mode="r")
    by_id = {row.image_id: row for row in test}
    saved = load_predictions(args.artifacts / "track_a_fourth_pass/predictions.csv")
    detected = [by_id[row["image_id"]] for row in saved]
    if len(detected) != 2000 or len({row.image_id for row in detected}) != 2000 or any(
        row.user_id != box["user_id"] for row, box in zip(detected, saved, strict=True)
    ):
        raise ValueError("The detected test crop list does not match Experiment 9.")
    report = {"folds": fold_report}
    for name, rows in (("detected_test", detected), ("annotated_test", test)):
        report[name] = write_test(root, name, source, rows, base, specialist, locked, args.workers)
        print(name, json.dumps(report[name]), flush=True)
    save_json(root / "metrics.json", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("dataset/track_a_data"))
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    root = args.artifacts / "track_b_specialist"
    root.mkdir(exist_ok=True)
    with (root / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args, root)


if __name__ == "__main__":
    main()
