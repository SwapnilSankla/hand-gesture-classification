"""Scale the direct detector, shared reranker, and foreground map to all training photos."""

import argparse
import fcntl
import json
from functools import partial
from pathlib import Path
from random import Random

import numpy as np

from .compare_track_a_boosted_detector import fit_detector
from .compare_track_a_combined_proposals import inputs
from .compare_track_a_direct_rectangles import MINER_ROUNDS, MINING_PHOTOS
from .compare_track_a_edge_refinement import digest
from .compare_track_a_detector_context import TRAIN_PHOTOS
from .data import read_annotations, split_by_person
from .track_a_direct_rectangles import DIRECT_WIDTH, detector_samples, mined_samples
from .track_a_foreground_map import patch_batch
from .train_track_a_full import SEED, SHARD_PHOTOS, feature_shards, save_json


def training_plan(data_dir, artifacts):
    old, hog, direct, pilot, tuning, test, fold_by_user = inputs(data_dir, artifacts)
    annotations = data_dir / "train.csv"
    all_training, _ = split_by_person(list(read_annotations(annotations)), test_size=0.2, seed=SEED)
    permutation = Random(SEED).sample(all_training, len(all_training))
    tuning_users = {row.user_id for row in tuning}
    pilot_ids = {row.image_id for row in pilot}
    clean = pilot + [
        row for row in permutation if row.user_id not in tuning_users and row.image_id not in pilot_ids
    ]
    held = [row for row in permutation if row.user_id in tuning_users]
    training = clean + held
    if len({row.image_id for row in training}) != len(all_training) or len(training) != len(all_training):
        raise ValueError("The full training order lost or repeated photos.")
    if {row.user_id for row in clean} & tuning_users:
        raise ValueError("The tuning fit includes tuning people.")
    return old, hog, direct, clean, held, tuning, test, fold_by_user


def reusable_batches(root, original_count):
    paths = {
        start: root / f"{start:06d}.npz" for start in range(0, original_count - SHARD_PHOTOS + 1, SHARD_PHOTOS)
    }
    if not all(path.is_file() for path in paths.values()):
        raise ValueError(f"Incomplete input checkpoint: {root}")
    return paths


def fit_direct_full(root, photos, training, folds, tune_allowed, base, workers):
    models, counts = [], []
    for index, excluded in [(0, -1), *((fold + 1, fold) for fold in range(3))]:
        allowed = None if index == 0 else tune_allowed
        eligible = [
            row for i, row in enumerate(training)
            if folds[i] != excluded and (allowed is None or allowed[i])
        ]
        mining = Random(SEED).sample(eligible, min(MINING_PHOTOS, len(eligible)))
        filename = root / f"detector_{index}.ubj"
        folder = f"detector_negatives_{index}"
        if filename.is_file():
            negatives = [
                root / folder / f"{offset:06d}.npz" for offset in range(0, len(mining), SHARD_PHOTOS)
            ]
            if not all(path.is_file() for path in negatives):
                raise ValueError(f"Incomplete hard-negative bank for {filename.name}.")
        else:
            preliminary, _ = fit_detector(
                root / f"preliminary_{index}.ubj", base, workers, folds=folds, excluded=excluded,
                feature_width=DIRECT_WIDTH, rounds=MINER_ROUNDS, allowed_owners=allowed,
            )
            negatives = feature_shards(
                root, folder, mining, workers, partial(mined_samples, photos, index, preliminary),
            )
        model, count = fit_detector(
            filename, base + negatives, workers, folds=folds, excluded=excluded,
            feature_width=DIRECT_WIDTH, allowed_owners=allowed,
        )
        models.append(model)
        counts.append(count)
    return models[0], tuple(models[1:]), counts


def foreground_patches(root, photos, clean, held, workers):
    with (root / "foreground_patches.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        patcher = partial(patch_batch, photos)
        clean_files = feature_shards(root, "tune_fit_patches", clean, workers, patcher)
        held_files = feature_shards(root, "added_patches", held, workers, patcher, start_offset=len(clean))
    return clean_files, held_files


def run(args):
    art, root = args.artifacts, args.output_dir
    old, hog, direct, clean, held, tuning, test, fold_by_user = training_plan(args.data_dir, art)
    training = clean + held
    photos = args.data_dir / "photos/train"
    folds = np.array([fold_by_user[row.user_id] for row in training], dtype=np.int8)
    allowed = np.arange(len(training)) < len(clean)
    config = {
        "schema": 1, "training_photos": len(training), "tune_excluded_photos": len(held),
        "source_sha256": [digest(path) for path in (
            args.data_dir / "train.csv", hog / "run.json", old / "run.json", direct / "run.json",
            art / "track_a_combined_proposals" / "run.json",
        )],
    }
    manifest = root / "run.json"
    if manifest.exists() and json.loads(manifest.read_text()) != config:
        raise ValueError("The saved full-training checkpoints use a different experiment.")
    save_json(manifest, config)
    print(f"Final training uses {len(training):,} photos; tuning fits use {len(clean):,} photos.", flush=True)
    base = feature_shards(
        root, "detector_samples", training, args.workers, partial(detector_samples, photos),
        reusable=reusable_batches(direct / "detector_samples", TRAIN_PHOTOS),
    )
    models = fit_direct_full(root, photos, training, folds, allowed, base, args.workers)
    save_json(root / "detector_metrics.json", {"training_windows": models[2], "full_training_photos": len(training)})
    if not args.prepare_only:
        from .track_a_full_combined_finish import finish
        finish(args, old, hog, clean, held, tuning, test, fold_by_user, folds, models)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("dataset/track_a_data"))
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--workers", type=int, default=6)
    stage = parser.add_mutually_exclusive_group()
    stage.add_argument("--prepare-only", action="store_true", help="Stop after checkpointing the full and fold detectors.")
    stage.add_argument("--foreground-patches-only", action="store_true", help="Prepare the independent foreground patch cache.")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.output_dir is None:
        args.output_dir = args.artifacts / "track_a_full_combined"
    args.output_dir.mkdir(exist_ok=True)
    if args.foreground_patches_only:
        _, _, _, clean, held, _, _, _ = training_plan(args.data_dir, args.artifacts)
        path = args.output_dir / "run.json"
        if not path.is_file() or (json.loads(path.read_text())["training_photos"] != len(clean) + len(held)):
            parser.error("Initialize the matching full-data checkpoint before preparing foreground patches.")
        foreground_patches(args.output_dir, args.data_dir / "photos/train", clean, held, args.workers)
        return
    with (args.output_dir / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args)


if __name__ == "__main__":
    main()
