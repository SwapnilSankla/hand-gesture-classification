"""Fit a second box-refinement pass and evaluate it with frozen candidate picks."""

import argparse
import csv
import fcntl
import hashlib
import json
from functools import partial
from pathlib import Path
from random import Random

import joblib
import numpy as np
from PIL import Image
from threadpoolctl import threadpool_limits

from .compare_track_a_refined_crops import crop_features, full_model_candidates, read_arrays, reusable_run
from .compare_track_a_rerankers import mean_gain_interval, summarize
from .data import read_annotations, split_by_person
from .full_track_a_candidates import DiskBackedRegressor, RANK_FEATURES, REFINER_FEATURES
from .refine_track_a_boxes import TRAIN_MIN_IOU, anchor_corners, ious_for_boxes, refine_boxes
from .rerank_track_a import best_ranked_index, person_fold_assignments
from .rerank_track_a_rectangles import load_predictions
from .train_track_a import image_path
from .train_track_a_full import SEED, SHARD_PHOTOS, feature_shards, save_json, save_model, saved_test_rows


MAX_EDGE_SHIFT = 0.25
EDGES = ("left", "top", "right", "bottom")
SCORES = ("current", "second_pass", "best_current", "best_second_pass")
THIRD_PASS_SCORES = ("current", "second_pass", "third_pass", "best_current", "best_second_pass", "best_third_pass")


def truth_corners(boxes):
    return np.concatenate((boxes[..., :2], boxes[..., :2] + boxes[..., 2:]), axis=-1)


def edge_scales(boxes):
    sizes = boxes[:, 2:] - boxes[:, :2]
    return np.concatenate((sizes, sizes), axis=1)


def apply_edge_pass(boxes, features, regressors):
    offsets = np.column_stack([regressor.predict(features) for regressor in regressors])
    return np.clip(boxes + np.clip(offsets, -MAX_EDGE_SHIFT, MAX_EDGE_SHIFT) * edge_scales(boxes), 0, 1)


def apply_by_fold(boxes, features, fold_ids, models, apply):
    result = np.empty_like(boxes)
    for fold, regressors in enumerate(models):
        chosen = fold_ids == fold
        if np.any(chosen):
            result[chosen] = apply(boxes[chosen], features[chosen], regressors)
    return result


def edge_training_shard(cache, crop_dir, reused, truth, folds, fold_refiners, start, rows):
    with np.load(cache / f"{start:06d}.npz") as source, np.load(
        reused.get(start, crop_dir / f"{start:06d}.npz")
    ) as crops:
        saved_iou = crops["targets"]
        if len(saved_iou) != len(source["owners"]):
            raise ValueError(f"Candidate rows do not match the corrected-crop cache at photo {start}.")
        keep = saved_iou >= TRAIN_MIN_IOU
        owners = source["owners"][keep]
        if np.any((owners < start) | (owners >= start + len(rows))):
            raise ValueError(f"Candidate photo IDs do not match the training order at photo {start}.")
        vectors = source["features"][keep, :REFINER_FEATURES]
        features = crops["refined_crop"][keep]
    raw = anchor_corners(vectors[:, -5:-1].astype(np.float64))
    corrected = apply_by_fold(raw, vectors, folds[owners], fold_refiners, refine_boxes)
    expected = truth[owners]
    np.testing.assert_allclose(ious_for_boxes(corrected, expected), saved_iou[keep], atol=1e-12, rtol=1e-10)
    targets = (expected - corrected) / edge_scales(corrected)
    return {
        "features": features,
        "targets": np.clip(targets, -MAX_EDGE_SHIFT, MAX_EDGE_SHIFT),
        "owners": owners,
    }


def third_pass_training_shard(
    cache, crop_dir, reused, previous, photos, colour, truth, folds, fold_refiners, fold_edges, start, rows,
):
    name = f"{start:06d}.npz"
    with np.load(cache / name) as source, np.load(reused.get(start, crop_dir / name)) as crops, np.load(
        previous / name
    ) as edges:
        first_iou = crops["targets"]
        keep = first_iou >= TRAIN_MIN_IOU
        owners = edges["owners"]
        np.testing.assert_array_equal(source["owners"][keep], owners)
        original = source["features"][keep, :REFINER_FEATURES]
        features = edges["features"]
    raw = anchor_corners(original[:, -5:-1].astype(np.float64))
    first = apply_by_fold(raw, original, folds[owners], fold_refiners, refine_boxes)
    np.testing.assert_allclose(ious_for_boxes(first, truth[owners]), first_iou[keep], atol=1e-12, rtol=1e-10)
    second = apply_by_fold(first, features, folds[owners], fold_edges, apply_edge_pass)
    usable = ious_for_boxes(second, truth[owners]) >= TRAIN_MIN_IOU
    owners, second, original = owners[usable], second[usable], original[usable]
    features = np.empty((len(owners), RANK_FEATURES), dtype=np.float32)
    bounds = np.searchsorted(owners, np.arange(start, start + len(rows) + 1))
    for index, row in enumerate(rows):
        group = slice(bounds[index], bounds[index + 1])
        if group.start == group.stop:
            continue
        with Image.open(image_path(photos, row)) as photo:
            features[group], = crop_features(photo, (second[group],), original[group], colour)
    targets = (truth[owners] - second) / edge_scales(second)
    return {"features": features, "targets": np.clip(targets, -MAX_EDGE_SHIFT, MAX_EDGE_SHIFT), "owners": owners}


def fit_edge_models(root, shards, targets, include=None):
    root.mkdir(exist_ok=True)
    paths = [root / f"{edge}.joblib" for edge in EDGES]
    if all(path.is_file() for path in paths):
        return tuple(joblib.load(path) for path in paths)
    scratch = root / "edge_matrix.npy"
    size = len(targets) if include is None else int(include.sum())
    with np.load(shards[0]) as shard:
        width = shard["features"].shape[1]
    matrix = np.lib.format.open_memmap(scratch, mode="w+", dtype=np.float64, shape=(size, width))
    start = 0
    source_start = 0
    for file in shards:
        with np.load(file) as shard:
            features = shard["features"]
            if include is not None:
                source_end = source_start + len(features)
                features = features[include[source_start:source_end]]
                source_start = source_end
            matrix[start:start + len(features)] = features
            start += len(features)
    matrix.flush()
    if include is not None:
        targets = targets[include]
    models = []
    for path, target in zip(paths, targets.T, strict=True):
        if path.is_file():
            model = joblib.load(path)
        else:
            print(f"Fitting {root.name}/{path.stem} on {len(target):,} input boxes.", flush=True)
            model = DiskBackedRegressor(
                max_iter=100, max_leaf_nodes=15, min_samples_leaf=40, early_stopping=False, random_state=SEED,
            ).fit(matrix, target)
            save_model(path, model)
        models.append(model)
    del matrix
    scratch.unlink()
    return tuple(models)


def score_batch(photos, model, edge_passes, _start, rows):
    scores = np.zeros((len(rows), 2 * (len(edge_passes) + 1)))
    for index, row in enumerate(rows):
        with Image.open(image_path(photos, row)) as photo:
            candidates = full_model_candidates(photo, model)
            if candidates is None:
                continue
            _, vectors, original, boxes = candidates
            chosen = best_ranked_index(model["ranker"], original)
            truth = truth_corners(np.asarray(row.box))
            overlaps = [ious_for_boxes(boxes, truth)]
            for models in edge_passes:
                features, = crop_features(photo, (boxes,), vectors, model["colour"])
                boxes = apply_edge_pass(boxes, features, models)
                overlaps.append(ious_for_boxes(boxes, truth))
        scores[index] = (*(ious[chosen] for ious in overlaps), *(ious.max() for ious in overlaps))
    return {"scores": scores}


def report_comparison(root, scores, saved, owners, prior=None):
    columns = SCORES if prior is None else THIRD_PASS_SCORES
    halves = scores.shape[1] // 2
    recorded = [[float(row["train_full_iou"]), float(row["best_refined_iou"])] for row in saved]
    np.testing.assert_allclose(scores[:, [0, halves]], recorded, atol=1e-12, rtol=1e-10)
    if prior is not None:
        if [(r["image_id"], r["user_id"]) for r in prior] != [(r["image_id"], r["user_id"]) for r in saved]:
            raise ValueError("The saved two-pass predictions use a different test manifest.")
        expected = [[float(row["second_pass"]), float(row["best_second_pass"])] for row in prior]
        np.testing.assert_allclose(scores[:, [1, halves + 1]], expected, atol=1e-12, rtol=1e-10)
    users = [row["user_id"] for row in saved]
    report = {
        "training_photos_with_eligible_boxes": int(np.unique(owners).size),
        ("training_first_pass_boxes" if prior is None else "training_two_pass_boxes"): len(owners),
        "test_photos": len(saved),
        "test_users": len(set(users)),
        **{key: summarize(values) for key, values in zip(columns, scores.T, strict=True)},
        "selected_mean_iou_gain_ci_95_by_user": mean_gain_interval(scores[:, halves - 1] - scores[:, halves - 2], users, SEED),
        "best_mean_iou_gain_ci_95_by_user": mean_gain_interval(scores[:, -1] - scores[:, -2], users, SEED),
    }
    tmp = root / "predictions.csv.tmp"
    with tmp.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("image_id", "user_id", *columns))
        writer.writerows((row["image_id"], row["user_id"], *values) for row, values in zip(saved, scores, strict=True))
    tmp.replace(root / "predictions.csv")
    save_json(root / "metrics.json", report)
    print(json.dumps(report, indent=2), flush=True)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(args):
    root, source = args.output_dir, args.full_dir
    annotations = args.data_dir / "train.csv"
    metadata = json.loads((source / "run.json").read_text())
    if metadata["annotations_sha256"] != digest(annotations):
        raise ValueError("The training annotations differ from the candidate cache.")
    train, test = split_by_person(list(read_annotations(annotations)), test_size=0.2, seed=SEED)
    train = Random(SEED).sample(train, len(train))
    if (metadata["seed"], metadata["shard_photos"], metadata["train_photos"]) != (SEED, SHARD_PHOTOS, len(train)):
        raise ValueError("The full-run checkpoint uses a different training order.")
    model_path = source / "model.joblib"
    test_path = source / "predictions.csv"
    crop_config = {
        "source": str(source.resolve()), "data": metadata, "scorer_training_photos": len(train),
        "model_sha256": digest(model_path), "test_sha256": digest(test_path),
    }
    if json.loads((args.crop_dir / "run.json").read_text()) != crop_config:
        raise ValueError("The corrected-crop cache belongs to a different model or test manifest.")
    fold_dir, reused = reusable_run(args.fold_dir, crop_config)
    fold_dir = fold_dir or args.crop_dir
    fold_paths = [fold_dir / f"refiner_fold_{fold + 1}.joblib" for fold in range(3)]
    config = crop_config | {
        "fold_refiner_sha256": [digest(path) for path in fold_paths],
        "min_training_iou": TRAIN_MIN_IOU,
        "max_edge_shift": MAX_EDGE_SHIFT,
    }
    previous = args.second_pass_dir
    previous_models, prior_predictions = (), None
    if args.third_pass:
        if json.loads((previous / "run.json").read_text()) != config:
            raise ValueError("The two-pass checkpoints use different input models or data.")
        previous_paths = [previous / f"{edge}.joblib" for edge in EDGES]
        previous_models = tuple(joblib.load(path) for path in previous_paths)
        prior_predictions = load_predictions(previous / "predictions.csv")
        config |= {
            "edge_pass": 3,
            "second_pass_sha256": [digest(path) for path in previous_paths],
            "second_pass_predictions_sha256": digest(previous / "predictions.csv"),
        }
    run_config = root / "run.json"
    if run_config.exists() and json.loads(run_config.read_text()) != config:
        raise ValueError("The saved edge checkpoints belong to a different experiment.")
    save_json(run_config, config)
    folds = person_fold_assignments(train, SEED)
    truth = truth_corners(np.asarray([row.box for row in train]))
    fold_refiners = tuple(joblib.load(path) for path in fold_paths)
    model = joblib.load(model_path)
    photos = args.data_dir / "photos/train"
    cache, crop_cache = source / "candidates", args.crop_dir / "training"
    if args.third_pass:
        previous_shards = [
            previous / "training" / f"{start:06d}.npz" for start in range(0, len(train), SHARD_PHOTOS)
        ]
        previous_targets, owners = (read_arrays(previous_shards, key) for key in ("targets", "owners"))
        with threadpool_limits(limits=args.workers, user_api="openmp"):
            fold_edges = tuple(
                fit_edge_models(root / f"second_pass_fold_{fold + 1}", previous_shards, previous_targets, folds[owners] != fold)
                for fold in range(3)
            )
        build = partial(
            third_pass_training_shard, cache, crop_cache, reused, previous / "training",
            photos, model["colour"], truth, folds, fold_refiners, fold_edges,
        )
    else:
        build = partial(edge_training_shard, cache, crop_cache, reused, truth, folds, fold_refiners)
    shards = feature_shards(root, "training", train, args.workers, build)
    targets = read_arrays(shards, "targets")
    with threadpool_limits(limits=args.workers, user_api="openmp"):
        edge_models = fit_edge_models(root, shards, targets)

    saved = saved_test_rows(test, test_path)
    test_by_id = {row.image_id: row for row in test}
    test_rows = [test_by_id[row["image_id"]] for row in saved]
    passes = (previous_models, edge_models) if args.third_pass else (edge_models,)
    test_shards = feature_shards(root, "test", test_rows, args.workers, partial(score_batch, photos, model, passes))
    report_comparison(root, read_arrays(test_shards, "scores"), saved, read_arrays(shards, "owners"), prior_predictions)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("dataset/track_a_data"))
    parser.add_argument("--full-dir", type=Path, default=Path("artifacts/track_a_full"))
    parser.add_argument("--crop-dir", type=Path, default=Path("artifacts/track_a_refined_crops_full"))
    parser.add_argument("--fold-dir", type=Path, default=Path("artifacts/track_a_refined_crops"))
    parser.add_argument("--second-pass-dir", type=Path, default=Path("artifacts/track_a_edge_refinement"))
    parser.add_argument("--third-pass", action="store_true")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if args.output_dir is None:
        name = "track_a_edge_refinement_third" if args.third_pass else "track_a_edge_refinement"
        args.output_dir = Path("artifacts") / name
    sources = {path.resolve() for path in (args.full_dir, args.crop_dir, args.fold_dir)}
    if args.third_pass:
        sources.add(args.second_pass_dir.resolve())
    if args.workers < 1 or args.output_dir.resolve() in sources:
        parser.error("Use at least one worker and an output directory separate from the saved runs.")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args)


if __name__ == "__main__":
    main()
