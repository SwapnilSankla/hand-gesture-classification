"""Compare post-refinement IoU scorers using original and corrected crop features."""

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
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from .color_contours import candidate_colour_cues
from .compare_track_a_rerankers import mean_gain_interval, summarize
from .data import read_annotations, split_by_person
from .full_track_a_candidates import RANK_FEATURES, REFINER_FEATURES
from .refine_track_a_boxes import (
    TRAIN_MIN_IOU, anchor_corners, correction_targets, fit_refiners, ious_for_boxes, refine_boxes,
)
from .rerank_track_a import best_ranked_index, person_fold_assignments, ranking_features, shortlist
from .rerank_track_a_rectangles import crop_hog, expanded_candidates
from .train_track_a import image_path
from .train_track_a_full import (
    SEED, SHARD_PHOTOS, feature_shards, save_json, save_model, saved_test_rows,
)


SCORER_TRAIN_PHOTOS = 10_000
VARIANTS = ("original_crop", "refined_crop")


def fit_fold_refiner(path, files, boxes, folds, excluded):
    if path.exists():
        return joblib.load(path)
    count = 0
    for file in files:
        with np.load(file) as shard:
            count += ((folds[shard["owners"]] != excluded) & (shard["ious"] >= TRAIN_MIN_IOU)).sum()
    scratch = path.with_suffix(".npy")
    matrix = np.lib.format.open_memmap(scratch, mode="w+", dtype=np.float64, shape=(int(count), REFINER_FEATURES))
    targets = np.empty((count, 4))
    start = 0
    for file in files:
        with np.load(file) as shard:
            owners = shard["owners"]
            keep = (folds[owners] != excluded) & (shard["ious"] >= TRAIN_MIN_IOU)
            features = shard["features"][keep, :REFINER_FEATURES]
        end = start + len(features)
        matrix[start:end] = features
        targets[start:end] = correction_targets(features[:, -5:-1], boxes[owners[keep]])
        start = end
    matrix.flush()
    print(f"Fitting held-out refiner {excluded + 1} on {count:,} overlapping boxes.", flush=True)
    refiners = fit_refiners(matrix, targets, SEED)
    save_model(path, refiners)
    del matrix
    scratch.unlink()
    return refiners


def paired_features(photo, raw, corrected, vectors, colour):
    both = np.concatenate((raw, corrected))
    gray = photo.convert("L")
    # Use the same crop transform for both arms and retain identical proposal metadata.
    hog = np.asarray([crop_hog(gray, box) for box in both])
    cues = candidate_colour_cues(photo, both, colour)
    return np.split(np.column_stack((hog, np.tile(vectors[:, -8:], (2, 1)), cues)), 2)


def crop_training_shard(cache, photos, folds, fold_refiners, colour, start, rows):
    with np.load(cache / f"{start:06d}.npz") as shard:
        owners = shard["owners"]
        end = np.searchsorted(owners, start + len(rows))
        owners = owners[:end]
        vectors = shard["features"][:end, :REFINER_FEATURES]
        weights = shard["weights"][:end]
    raw = anchor_corners(vectors[:, -5:-1].astype(np.float64))
    features = {key: np.empty((len(owners), RANK_FEATURES), dtype=np.float32) for key in VARIANTS}
    targets = np.empty(len(owners))
    edges = np.searchsorted(owners, np.arange(start, start + len(rows) + 1))
    for index, row in enumerate(rows):
        group = slice(edges[index], edges[index + 1])
        if group.start == group.stop:
            continue
        corrected = refine_boxes(raw[group], vectors[group], fold_refiners[folds[start + index]])
        with Image.open(image_path(photos, row)) as photo:
            pair = paired_features(photo, raw[group], corrected, vectors[group], colour)
        for key, values in zip(VARIANTS, pair, strict=True):
            features[key][group] = values
        x, y, w, h = row.box
        targets[group] = ious_for_boxes(corrected, np.array([x, y, x + w, y + h]))
    return {**features, "targets": targets, "weights": weights}


def fit_scorer(root, name, files, targets, weights):
    checkpoint = root / f"{name}.joblib"
    if checkpoint.exists():
        return joblib.load(checkpoint)
    scratch = checkpoint.with_suffix(".npy")
    matrix = np.lib.format.open_memmap(scratch, mode="w+", dtype=np.float64, shape=(len(targets), RANK_FEATURES))
    start = 0
    for file in files:
        with np.load(file) as shard:
            features = shard[name]
            matrix[start:start + len(features)] = features
            start += len(features)
    matrix.flush()
    print(f"Fitting {name} scorer on {len(matrix):,} paired candidates.", flush=True)
    scorer = HistGradientBoostingRegressor(
        max_iter=120, min_samples_leaf=40, early_stopping=False, random_state=SEED,
    ).fit(matrix, targets, sample_weight=weights)
    save_model(checkpoint, scorer)
    del matrix
    scratch.unlink()
    return scorer


def score_batch(photos, model, scorers, start, rows):
    scores = np.zeros((len(rows), 4))
    detector, settings = model["detector"], model["settings"]
    for index, row in enumerate(rows):
        with Image.open(image_path(photos, row)) as photo:
            windows = shortlist(photo, detector, settings["shortlist_limit"], settings["nms_iou"])
            if not windows:
                continue
            square = ranking_features(windows, photo.size, settings["hog_grid"])
            boxes = np.asarray([window.box for window in windows]) / (*photo.size, *photo.size)
            raw, vectors, original, _ = expanded_candidates(photo, boxes, square, model["colour"])
            corrected = refine_boxes(raw, vectors, model["refiners"])
            pair = paired_features(photo, raw, corrected, vectors, model["colour"])
        x, y, w, h = row.box
        overlaps = ious_for_boxes(corrected, np.array([x, y, x + w, y + h]))
        chosen = [best_ranked_index(model["ranker"], original)]
        chosen.extend(best_ranked_index(scorer, features) for scorer, features in zip(scorers, pair, strict=True))
        scores[index] = (*overlaps[chosen], overlaps.max())
    return {"scores": scores}


def write_comparison(root, saved, scores, training_photos, targets):
    columns = ("current", *VARIANTS, "best_refined_candidate")
    recorded = [[float(row["train_full_iou"]), float(row["best_refined_iou"])] for row in saved]
    np.testing.assert_allclose(scores[:, [0, 3]], recorded, atol=1e-12, rtol=1e-10)
    users = [row["user_id"] for row in saved]
    report = {
        "scorer_training_photos": training_photos,
        "scorer_training_candidates": len(targets),
        "test_photos": len(saved),
        "test_users": len(set(users)),
        **{name: summarize(values) for name, values in zip(columns, scores.T, strict=True)},
        "refined_vs_original_mean_iou_ci_95_by_user": mean_gain_interval(scores[:, 2] - scores[:, 1], users, SEED),
        "refined_vs_current_mean_iou_ci_95_by_user": mean_gain_interval(scores[:, 2] - scores[:, 0], users, SEED),
    }
    temporary = root / "predictions.csv.tmp"
    with temporary.open("w", encoding="utf-8", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(("image_id", "user_id", *columns))
        writer.writerows((row["image_id"], row["user_id"], *values) for row, values in zip(saved, scores, strict=True))
    temporary.replace(root / "predictions.csv")
    save_json(root / "metrics.json", report)
    print(json.dumps(report, indent=2))


def read_arrays(files, field):
    arrays = []
    for file in files:
        with np.load(file) as shard:
            arrays.append(shard[field])
    return np.concatenate(arrays)


def run(args):
    root, source = args.output_dir, args.full_dir
    annotations = args.data_dir / "train.csv"
    metadata = json.loads((source / "run.json").read_text())
    if metadata["annotations_sha256"] != hashlib.sha256(annotations.read_bytes()).hexdigest():
        raise ValueError("The training annotations differ from the candidate cache.")
    train, test = split_by_person(list(read_annotations(annotations)), test_size=0.2, seed=SEED)
    train = Random(SEED).sample(train, len(train))
    if (metadata["seed"], metadata["shard_photos"], metadata["train_photos"]) != (SEED, SHARD_PHOTOS, len(train)):
        raise ValueError("The full-run checkpoint uses a different training order.")
    saved = saved_test_rows(test, source / "predictions.csv")
    held_out = {row.image_id: row for row in test}
    test_rows = [held_out[row["image_id"]] for row in saved]
    model_path = source / "model.joblib"
    model = joblib.load(model_path)
    cache = source / "candidates"
    files = [cache / f"{start:06d}.npz" for start in range(0, len(train), SHARD_PHOTOS)]
    if not all(file.is_file() for file in files):
        raise ValueError("The full-run training candidate cache is incomplete.")
    config = {
        "source": str(source.resolve()), "data": metadata, "scorer_training_photos": SCORER_TRAIN_PHOTOS,
        "model_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
        "test_sha256": hashlib.sha256((source / "predictions.csv").read_bytes()).hexdigest(),
    }
    run_config = root / "run.json"
    if run_config.exists() and json.loads(run_config.read_text()) != config:
        raise ValueError("The saved checkpoints belong to a different comparison.")
    save_json(run_config, config)
    folds = person_fold_assignments(train, SEED)
    boxes = np.asarray([row.box for row in train])
    with threadpool_limits(limits=args.workers, user_api="openmp"):
        fold_refiners = tuple(
            fit_fold_refiner(root / f"refiner_fold_{fold + 1}.joblib", files, boxes, folds, fold)
            for fold in range(3)
        )
    photos = args.data_dir / "photos/train"
    training = train[:SCORER_TRAIN_PHOTOS]
    shards = feature_shards(root, "training", training, args.workers, partial(
        crop_training_shard, cache, photos, folds, fold_refiners, model["colour"],
    ))
    targets, weights = (read_arrays(shards, key) for key in ("targets", "weights"))
    with threadpool_limits(limits=args.workers, user_api="openmp"):
        scorers = tuple(fit_scorer(root, key, shards, targets, weights) for key in VARIANTS)
    test_shards = feature_shards(root, "test", test_rows, args.workers, partial(score_batch, photos, model, scorers))
    write_comparison(root, saved, read_arrays(test_shards, "scores"), len(training), targets)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("dataset/track_a_data"))
    parser.add_argument("--full-dir", type=Path, default=Path("artifacts/track_a_full"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/track_a_refined_crops"))
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if args.workers < 1 or args.output_dir.resolve() == args.full_dir.resolve():
        parser.error("Use at least one worker and an output directory separate from the full run.")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args)


if __name__ == "__main__":
    main()
