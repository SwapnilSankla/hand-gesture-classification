"""Compare the contextual linear SVM with boosted trees on the same windows."""

import argparse
import csv
import fcntl
import json
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import joblib
import numpy as np
import xgboost as xgb
from PIL import Image

from .compare_track_a_detector_context import (
    ContextMap, FEATURE_WIDTH, TOP_K, TRAIN_PHOTOS, refined_iou, scan, scanner_context_levels,
)
from .compare_track_a_edge_refinement import EDGES, digest, truth_corners
from .compare_track_a_final_crop_blend import load_edges
from .compare_track_a_refined_crops import read_arrays
from .compare_track_a_rerankers import mean_gain_interval, summarize
from .data import read_annotations, split_by_person
from .detection import STRIDE, ScoredWindow, non_maximum_suppression, window_box
from .refine_track_a_boxes import ious_for_boxes
from .rerank_track_a_rectangles import load_predictions
from .train_track_a import image_path
from .train_track_a_full import SEED, feature_shards, save_json, saved_test_rows


BOOST_PARAMS = {
    "objective": "binary:logistic", "tree_method": "hist", "max_depth": 5,
    "eta": 0.08, "max_bin": 64, "min_child_weight": 8, "seed": SEED,
}
ROUNDS = 200
COLUMNS = ("top_1", "top_5", "top_50", "best_refined", "scan_ms")


class WindowBatches(xgb.DataIter):
    def __init__(self, paths, class_weights, folds=None, excluded=None, cache_prefix=None, feature_width=FEATURE_WIDTH,
                 allowed_owners=None):
        super().__init__(release_data=True, cache_prefix=cache_prefix)
        self.paths = paths
        self.class_weights = class_weights
        self.folds = folds
        self.excluded = excluded
        self.feature_width = feature_width
        self.allowed_owners = allowed_owners
        self.reset()

    def reset(self):
        self.index = 0

    def next(self, input_data):
        while self.index < len(self.paths):
            with np.load(self.paths[self.index]) as shard:
                include = window_subset(shard, self.folds, self.excluded, self.allowed_owners)
                features = shard["features"][include]
                labels = (shard["labels"][include] > 0).astype(np.uint8)
            self.index += 1
            if features.shape != (len(labels), self.feature_width):
                raise ValueError("Cached window features do not match the detector.")
            if len(labels):
                input_data(data=features, label=labels, weight=self.class_weights[labels])
                return True
        return False


def window_subset(shard, folds, excluded, allowed_owners=None):
    allowed = allowed_owners[shard["owners"]] if allowed_owners is not None and "owners" in shard else True
    if excluded is None:
        return slice(None) if allowed is True else allowed
    if "models" in shard:
        models = shard["models"]
        if "owners" in shard:
            return allowed & ((models == excluded + 1) | ((models == -1) & (folds[shard["owners"]] != excluded)))
        return models == excluded + 1
    return allowed & (folds[shard["owners"]] != excluded)


class TrainingProgress(xgb.callback.TrainingCallback):
    def __init__(self, rounds=ROUNDS, kind="detector"):
        self.rounds = rounds
        self.kind = kind

    def after_iteration(self, model, epoch, evals_log):
        if (epoch + 1) % 50 == 0:
            print(f"  Fitted {epoch + 1}/{self.rounds} {self.kind} trees.", flush=True)
        return False


def fit_detector(path, files, workers, *, folds=None, excluded=None, external=False,
                 feature_width=FEATURE_WIDTH, rounds=ROUNDS, allowed_owners=None):
    counts = np.zeros(2, dtype=np.int64)
    for file in files:
        with np.load(file) as shard:
            labels = shard["labels"][window_subset(shard, folds, excluded, allowed_owners)] > 0
            counts += np.bincount(labels.astype(np.uint8), minlength=2)
    if np.any(counts == 0):
        raise ValueError("The cached detector windows need both labels.")
    if not path.is_file():
        print(f"Binning {counts.sum():,} balanced training windows for {path.name}.", flush=True)
        with TemporaryDirectory(dir=path.parent) as scratch:
            cache_prefix = str(Path(scratch) / "windows") if external else None
            batches = WindowBatches(
                files, counts.sum() / (2 * counts), folds, excluded, cache_prefix, feature_width, allowed_owners,
            )
            matrix_type = xgb.ExtMemQuantileDMatrix if external else xgb.QuantileDMatrix
            matrix = matrix_type(batches, max_bin=BOOST_PARAMS["max_bin"], nthread=workers)
            model = xgb.train(
                BOOST_PARAMS | {"nthread": workers}, matrix, num_boost_round=rounds, callbacks=[TrainingProgress(rounds)],
            )
            del matrix
        temp = path.with_name("boosted_detector.tmp.ubj")
        model.save_model(temp)
        temp.replace(path)
    model = xgb.Booster()
    model.load_model(path)
    model.set_param({"nthread": 1})
    return model, int(counts.sum())


def boosted_scan(photo, detector, context):
    windows = []
    for hog, local, scale_x, scale_y in scanner_context_levels(photo, context):
        height, width, _ = hog.shape
        features = np.concatenate((hog.reshape(height * width, -1), local.reshape(height * width, -1)), axis=1)
        margins = detector.inplace_predict(features, predict_type="margin").reshape(height, width)
        for y, x in np.argwhere(margins > 0):
            box = window_box(int(x) * STRIDE, int(y) * STRIDE, scale_x, scale_y)
            windows.append(ScoredWindow(box, float(margins[y, x]), hog[y, x]))
    return windows


def svm_scan(photo, detector, context):
    windows, = scan(photo, (detector,), context)
    return windows


def measured_shortlist(photo, detector, scanner, settings):
    start = perf_counter()
    windows = non_maximum_suppression(
        scanner(photo, detector, ContextMap(photo)),
        iou_threshold=settings["nms_iou"], limit=settings["shortlist_limit"],
    )
    return windows, (perf_counter() - start) * 1000


def score_batch(photos, svm, boosted, model, edges, start, rows):
    settings = model["settings"]
    scores = np.zeros((len(rows), 2, len(COLUMNS)))
    arms = ((svm, svm_scan), (boosted, boosted_scan))
    for index, row in enumerate(rows):
        truth = truth_corners(np.asarray(row.box))
        with Image.open(image_path(photos, row)) as photo:
            photo.load()
            order = (0, 1) if (start + index) % 2 == 0 else (1, 0)
            lists = [None, None]
            for arm in order:
                windows, elapsed = measured_shortlist(photo, *arms[arm], settings)
                lists[arm] = windows
                scores[index, arm, -1] = elapsed
            for arm, windows in enumerate(lists):
                if not windows:
                    continue
                boxes = np.asarray([window.box for window in windows]) / (*photo.size, *photo.size)
                overlap = ious_for_boxes(boxes, truth)
                scores[index, arm, :4] = (
                    *(overlap[:k].max() for k in TOP_K), refined_iou(photo, windows, model, edges, truth),
                )
    return {"scores": scores}


def report(root, saved, prior, scores, training_windows):
    ids = [(row["image_id"], row["user_id"]) for row in saved]
    if ids != [(row["image_id"], row["user_id"]) for row in prior]:
        raise ValueError("The saved SVM predictions use a different test manifest.")
    prior_columns = ("context_top_1", "context_top_5", "context_top_50", "context_best_refined")
    np.testing.assert_allclose(
        scores[:, 0, :4], [[float(row[k]) for k in prior_columns] for row in prior], atol=1e-12, rtol=1e-10,
    )
    users = [row["user_id"] for row in saved]
    metrics = {
        "training_photos": TRAIN_PHOTOS, "training_windows": training_windows,
        "test_photos": len(saved), "test_users": len(set(users)),
    }
    names = ("context_svm", "boosted_context")
    for arm, name in enumerate(names):
        times = scores[:, arm, -1]
        metrics[name] = {key: summarize(values) for key, values in zip(COLUMNS[:4], scores[:, arm, :4].T, strict=True)}
        metrics[name]["scan_ms"] = {"mean": float(times.mean()), "median": float(np.median(times)),
                                    "p90": float(np.quantile(times, 0.9))}
    for level, key in ((2, "top_50"), (3, "best_refined")):
        svm, boosted = (scores[:, :, level] >= 0.5).T
        metrics[f"{key}_recoveries"] = int((boosted & ~svm).sum())
        metrics[f"{key}_losses"] = int((svm & ~boosted).sum())
    metrics["best_refined_gain_ci_95_by_user"] = mean_gain_interval(scores[:, 1, 3] - scores[:, 0, 3], users, SEED)
    temp = root / "predictions.csv.tmp"
    with temp.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("image_id", "user_id", *(f"{arm}_{column}" for arm in names for column in COLUMNS)))
        writer.writerows((*identity, *values.ravel()) for identity, values in zip(ids, scores, strict=True))
    temp.replace(root / "predictions.csv")
    save_json(root / "metrics.json", metrics)
    print(json.dumps(metrics, indent=2), flush=True)


def run(args):
    a, root = args.artifacts, args.output_dir
    pilot, full, second, third = (a / name for name in (
        "track_a_detector_context", "track_a_full", "track_a_edge_refinement", "track_a_edge_refinement_third",
    ))
    annotation = args.data_dir / "train.csv"
    ref = json.loads((pilot / "run.json").read_text())
    base = ref["reference"]
    model_path, test_path, svm_path = full / "model.joblib", full / "predictions.csv", pilot / "detector_context.joblib"
    if (
        digest(annotation) != base["data"]["annotations_sha256"]
        or digest(model_path) != base["model_sha256"] or digest(test_path) != base["test_sha256"]
        or [digest(second / f"{edge}.joblib") for edge in EDGES] != base["second_pass_sha256"]
        or [digest(third / f"{edge}.joblib") for edge in EDGES] != ref["third_refiner_sha256"]
    ):
        raise ValueError("The frozen model, refiners or test data differ from the detector comparison.")
    prior_path = pilot / "predictions.csv"
    families = ("initial_features", "mined_negatives")
    files = [path for name in families for path in sorted((pilot / name).glob("*.npz"))]
    config = {
        "detector_pilot": ref, "svm_sha256": digest(svm_path), "svm_predictions_sha256": digest(prior_path),
        "training_shards": [str(path.relative_to(pilot)) for path in files], "boost_params": BOOST_PARAMS,
        "rounds": ROUNDS, "workers": args.workers,
    }
    config_path = root / "run.json"
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise ValueError("The saved boosted-detector checkpoints belong to a different run.")
    save_json(config_path, config)
    expected = json.loads((pilot / "metrics.json").read_text())
    cached_count = len(read_arrays(files, "labels"))
    if cached_count != expected["initial_training_windows"] + expected["shared_mined_windows"]:
        raise ValueError("The matched detector bank has missing or extra windows.")
    boosted, count = fit_detector(root / "boosted_detector.ubj", files, args.workers)
    _, test = split_by_person(list(read_annotations(annotation)), test_size=0.2, seed=SEED)
    saved = saved_test_rows(test, test_path)
    by_id = {row.image_id: row for row in test}
    refs = (load_edges(second), load_edges(third))
    rows = [by_id[row["image_id"]] for row in saved]
    score = partial(score_batch, args.data_dir / "photos/train", joblib.load(svm_path), boosted, joblib.load(model_path), refs)
    scored = feature_shards(root, "test", rows, args.workers, score)
    report(root, saved, load_predictions(prior_path), read_arrays(scored, "scores"), count)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("dataset/track_a_data"))
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if args.output_dir is None:
        args.output_dir = args.artifacts / "track_a_boosted_detector"
    if args.workers < 1:
        parser.error("The number of workers must be positive.")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args)


if __name__ == "__main__":
    main()
