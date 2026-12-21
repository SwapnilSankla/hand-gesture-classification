"""Compare finer direct-rectangle channels, then enlarge only the hard-negative bank."""

import argparse
import csv
import fcntl
import json
from functools import partial
from pathlib import Path
from random import Random

import joblib
import numpy as np
from PIL import Image

from .compare_track_a_boosted_detector import BOOST_PARAMS, ROUNDS, fit_detector
from .compare_track_a_boosted_rerank import load_detector
from .compare_track_a_direct_rectangles import (
    MINER_ROUNDS, MINING_PHOTOS, before_last_refiner, direct_shortlist, rectangle_vectors, refinement_paths,
)
from .compare_track_a_edge_refinement import EDGES, apply_edge_pass, digest, truth_corners
from .compare_track_a_final_crop_blend import load_edges
from .compare_track_a_full_combined import training_plan
from .compare_track_a_refined_crops import read_arrays
from .compare_track_a_rerankers import mean_gain_interval
from .refine_track_a_boxes import ious_for_boxes
from .track_a_direct_rectangles import ChannelMap, FineChannelMap, detector_samples, mined_samples
from .train_track_a import image_path
from .train_track_a_full import SEED, feature_shards, save_json


LARGE_MINING_PHOTOS = 4 * MINING_PHOTOS
METRICS = ("top_1", "best_top_5")
NAMES = ("coarse", "fine", "fine_more_hard_negatives")


def refinement_scores(photo, detector, channel_map, settings, colour, refiner, truth):
    boxes, margins = direct_shortlist(photo, detector, settings, channel_map=channel_map)
    if not len(boxes):
        return np.zeros(2), np.zeros((2, 4))
    vectors = rectangle_vectors(photo, boxes, margins)
    intermediate, appearance = before_last_refiner(photo, boxes, vectors, colour, refiner)
    refined = apply_edge_pass(intermediate, appearance, refiner[1][-1])
    iou = ious_for_boxes(refined, truth)
    choices = [0, int(iou.argmax())]
    return iou[choices], refined[choices]


def evaluate(photos, arms, settings, colour, refiners, by_user, _start, rows):
    metrics, boxes = [], []
    for row in rows:
        fold = by_user[row.user_id]
        truth = truth_corners(np.asarray(row.box))
        with Image.open(image_path(photos, row)) as photo:
            results = [
                refinement_scores(photo, models[fold], channels, settings, colour, refiners[fold], truth)
                for models, channels in arms
            ]
        iou, locations = zip(*results, strict=True)
        metrics.append(iou)
        boxes.append(locations)
    return {"scores": np.asarray(metrics), "boxes": np.asarray(boxes)}


def fit_fine(root, photos, base, training, folds, workers, *, large):
    models, cases = [], []
    for fold in range(3):
        index = fold + 1
        eligible = [row for row, assignment in zip(training, folds, strict=True) if assignment != fold]
        mining = Random(SEED).sample(eligible, MINING_PHOTOS)
        preliminary, _ = fit_detector(
            root / f"preliminary_{index}.ubj", base, workers, folds=folds, excluded=fold,
            feature_width=FineChannelMap.feature_width, rounds=MINER_ROUNDS,
        )
        miner = partial(mined_samples, photos, index, preliminary, channel_map=FineChannelMap)
        small_files = feature_shards(root, f"mined_{index}", mining, workers, miner)
        files = small_files
        if large:
            sampled = {row.image_id for row in mining}
            remaining = [row for row in eligible if row.image_id not in sampled]
            extra = Random(SEED + 1).sample(remaining, LARGE_MINING_PHOTOS - MINING_PHOTOS)
            files = small_files + feature_shards(root, f"extra_mined_{index}", extra, workers, miner)
        tag = "larger_bank" if large else "matched_bank"
        model, count = fit_detector(
            root / f"{tag}_{index}.ubj", base + files, workers, folds=folds, excluded=fold,
            feature_width=FineChannelMap.feature_width,
        )
        windows = 0
        for file in files:
            with np.load(file) as bank:
                windows += len(bank["labels"])
        cases.append({"training_photos": len(eligible), "total_windows": count, "hard_negative_windows": windows})
        models.append(model)
    return tuple(models), cases


def report(root, rows, scores, boxes, names, banks):
    users = [row.user_id for row in rows]
    comparisons = {}
    for column, (before, after) in enumerate(zip(names[:-1], names[1:], strict=True), start=1):
        gain = scores[:, column] - scores[:, column - 1]
        comparisons[f"{after}_vs_{before}"] = {
            metric: mean_gain_interval(gain[:, j], users, SEED) for j, metric in enumerate(METRICS)
        }
    results = {
        "tuning_photos": len(rows),
        "tuning_users": len(set(users)),
        "hard_negative_banks": banks,
        "mean_iou": {
            name: dict(zip(METRICS, scores[:, column].mean(axis=0).tolist(), strict=True))
            for column, name in enumerate(names)
        },
        "paired_mean_iou_gain_ci_95_by_user": comparisons,
    }
    temp = root / "tuning_predictions.csv.tmp"
    header = [
        f"{name}_{metric}_{field}" for name in names for metric in METRICS
        for field in ("iou", "left", "top", "right", "bottom")
    ]
    values = np.concatenate((scores[..., None], boxes), axis=-1).reshape(len(rows), -1)
    with temp.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("image_id", "user_id", *header))
        writer.writerows((row.image_id, row.user_id, *result) for row, result in zip(rows, values, strict=True))
    temp.replace(root / "tuning_predictions.csv")
    save_json(root / "metrics.json", results)
    print(json.dumps(results, indent=2), flush=True)


def run(args):
    root, art = args.output_dir, args.artifacts
    _, _, _, training, held, tuning, _, fold_by_user = training_plan(args.data_dir, art)
    folds = np.asarray([fold_by_user[row.user_id] for row in training], dtype=np.int8)
    model_path = art / "track_a_full" / "model.joblib"
    coarse_root = art / "track_a_full_combined"
    coarse_paths = [coarse_root / f"detector_{i + 1}.ubj" for i in range(3)]
    first, second, third, _ = refinement_paths(art)
    paths = [coarse_root / "run.json", args.data_dir / "train.csv", model_path, *coarse_paths, *first]
    paths += [p / f"{edge}.joblib" for p in (*second, *third) for edge in EDGES]
    config = {
        "schema": 1, "training_photos": len(training), "excluded_tuning_user_photos": len(held),
        "fine_grid": FineChannelMap.pool_grid, "normalization_pixels": FineChannelMap.gradient_normalization,
        "boost_params": BOOST_PARAMS, "rounds": ROUNDS, "miner_rounds": MINER_ROUNDS,
        "matched_mining_photos": MINING_PHOTOS, "larger_bank_mining_photos": LARGE_MINING_PHOTOS,
        "source_sha256": [digest(path) for path in paths],
    }
    manifest = root / "run.json"
    if manifest.exists() and json.loads(manifest.read_text()) != config:
        raise ValueError("The fine-detector checkpoints belong to a different split or configuration.")
    save_json(manifest, config)
    photos = args.data_dir / "photos/train"
    base = feature_shards(root, "fine_detector_samples", training, args.workers,
                          partial(detector_samples, photos, channel_map=FineChannelMap))
    if args.prepare_only:
        return
    fine, small_bank = fit_fine(root, photos, base, training, folds, args.workers, large=False)
    coarse = tuple(map(load_detector, coarse_paths))
    model = joblib.load(model_path)
    settings = model["settings"] | {"shortlist_limit": 5}
    colour = model["colour"]
    refiners = tuple((joblib.load(path), (load_edges(second[i]), load_edges(third[i]))) for i, path in enumerate(first))
    fitted = feature_shards(root, "tuning_matched", tuning, args.workers, partial(
        evaluate, photos, ((coarse, ChannelMap), (fine, FineChannelMap)), settings, colour, refiners, fold_by_user,
    ))
    scores, boxes = (read_arrays(fitted, key) for key in ("scores", "boxes"))
    banks = {"fine": small_bank}
    report(root, tuning, scores, boxes, NAMES[:2], banks)

    larger, expanded_bank = fit_fine(root, photos, base, training, folds, args.workers, large=True)
    tune = feature_shards(root, "tuning_larger_bank", tuning, args.workers, partial(
        evaluate, photos, ((larger, FineChannelMap),), settings, colour, refiners, fold_by_user,
    ))
    banks["fine_more_hard_negatives"] = expanded_bank
    report(root, tuning, np.concatenate((scores, read_arrays(tune, "scores")), axis=1),
           np.concatenate((boxes, read_arrays(tune, "boxes")), axis=1), NAMES, banks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("dataset/track_a_data"))
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--prepare-only", action="store_true", help="Cache examples without fitting the fold detectors.")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.output_dir is None:
        args.output_dir = args.artifacts / "track_a_fine_detector"
    args.output_dir.mkdir(exist_ok=True)
    with (args.output_dir / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args)


if __name__ == "__main__":
    main()
