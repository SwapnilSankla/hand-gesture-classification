"""Replace the full-data combined pipeline's direct detector with the fine-grid model."""

import argparse
import fcntl
import json
from functools import partial
from pathlib import Path
from random import Random

import joblib
import numpy as np
from PIL import Image

from .compare_track_a_boosted_detector import fit_detector
from .compare_track_a_boosted_rerank import load_detector
from .compare_track_a_direct_rectangles import (
    MINER_ROUNDS, MINING_PHOTOS, direct_shortlist, rectangle_vectors, refined_crops, refinement_paths,
)
from .compare_track_a_edge_refinement import EDGES, digest, truth_corners
from .compare_track_a_final_crop_blend import load_edges
from .compare_track_a_fine_detector import LARGE_MINING_PHOTOS
from .compare_track_a_full_combined import training_plan
from .compare_track_a_refined_crops import read_arrays
from .full_track_a_candidates import RANK_FEATURES
from .refine_track_a_boxes import ious_for_boxes
from .rerank_track_a_rectangles import load_predictions
from .track_a_direct_rectangles import FineChannelMap, detector_samples, mined_samples
from .track_a_full_combined_candidates import band_sample, read_candidate_counts
from .track_a_full_combined_finish import WEIGHT_GRID, fit_scores, score_batch, write_results
from .train_track_a import image_path
from .train_track_a_full import SEED, SHARD_PHOTOS, feature_shards, fit_ranker, mine_ranker_negatives, save_json, saved_test_rows


LABEL_FIELDS = ("ious", "targets", "weights")


def rebuild_direct(photos, original, start, rows, *, detectors, folds, settings, colour, refiners):
    with np.load(original / f"{start:06d}.npz") as data:
        raw = data["features"]
        hog = raw[:, -1] == 0
        stored = {"features": raw[hog]}
        for key in ("final_crop", "owners", *LABEL_FIELDS):
            stored[key] = data[key][hog]
    owners = stored["owners"]
    if np.any((owners < start) | (owners >= start + len(rows))) or np.any(owners[1:] < owners[:-1]):
        raise ValueError("The HOG proposal checkpoint uses a different photo order.")
    edges = np.searchsorted(owners, np.arange(start, start + len(rows) + 1))
    batches = {key: [] for key in ("features", "final_crop", "owners", *LABEL_FIELDS)}
    for i, row in enumerate(rows):
        index = start + i
        fold = folds[index]
        keep = slice(edges[i], edges[i + 1])
        result = {key: value[keep] for key, value in stored.items()}
        truth = truth_corners(np.asarray(row.box))
        with Image.open(image_path(photos, row)) as photo:
            boxes, margins = direct_shortlist(photo, detectors[fold], settings, channel_map=FineChannelMap)
            overlap = ious_for_boxes(boxes, truth)
            selected, weights = band_sample(overlap, np.random.default_rng(SEED + index))
            if len(selected):
                vectors = rectangle_vectors(photo, boxes, margins, selected)
                raw, refined, final = refined_crops(photo, boxes[selected], vectors, colour, refiners[fold])
                source = np.ones(len(selected), dtype=np.float32)
                direct = {
                    "features": np.column_stack((raw, source)),
                    "final_crop": np.column_stack((final, source)),
                    "ious": overlap[selected], "targets": ious_for_boxes(refined, truth), "weights": weights,
                    "owners": np.full(len(selected), index, dtype=np.int32),
                }
                result = {key: np.concatenate((value, direct[key])) for key, value in result.items()}
        for key, value in result.items():
            batches[key].append(value)
    result = {key: np.concatenate(parts) for key, parts in batches.items()}
    result["square"] = np.ones(len(result["owners"]), dtype=bool)
    if result["features"].shape[1] != RANK_FEATURES + 1:
        raise ValueError("The combined training feature layout has changed.")
    return result


def fit_final_detector(root, fine, photos, clean, held, workers):
    clean_files = [
        fine / "fine_detector_samples" / f"{start:06d}.npz" for start in range(0, len(clean), SHARD_PHOTOS)
    ]
    if not all(path.is_file() for path in clean_files):
        raise ValueError("The existing fine-detector window cache is incomplete.")
    extra = feature_shards(
        root, "added_detector_samples", held, workers, partial(detector_samples, photos, channel_map=FineChannelMap),
        start_offset=len(clean),
    )
    base = clean_files + extra
    initial, _ = fit_detector(
        root / "preliminary.ubj", base, workers, feature_width=FineChannelMap.feature_width, rounds=MINER_ROUNDS,
    )
    training = clean + held
    sample = Random(SEED).sample(training, MINING_PHOTOS)
    seen = {row.image_id for row in sample}
    remaining = [row for row in training if row.image_id not in seen]
    sample += Random(SEED + 1).sample(remaining, LARGE_MINING_PHOTOS - MINING_PHOTOS)
    negatives = feature_shards(
        root, "final_detector_negatives", sample, workers, partial(mined_samples, photos, 0, initial, channel_map=FineChannelMap),
    )
    return fit_detector(root / "fine_detector.ubj", base + negatives, workers, feature_width=FineChannelMap.feature_width)


def run(args):
    art, root = args.artifacts, args.output_dir
    old, hog, _, clean, held, tuning, test, fold_by_user = training_plan(args.data_dir, art)
    coarse = art / "track_a_full_combined"
    fine = art / "track_a_fine_detector"
    fine_settings = json.loads((fine / "run.json").read_text())
    previous = json.loads((coarse / "metrics.json").read_text())
    if ((fine_settings["training_photos"], fine_settings["larger_bank_mining_photos"],
         fine_settings["fine_grid"], fine_settings["normalization_pixels"])
        != (len(clean), LARGE_MINING_PHOTOS, FineChannelMap.pool_grid, FineChannelMap.gradient_normalization)
        or (previous["training_photos"], previous["training_without_tuning_people"]) != (len(clean) + len(held), len(clean))):
        raise ValueError("The reference checkpoints do not match the full-data experiment.")
    photos = args.data_dir / "photos/train"
    first, second, third, final_edges = refinement_paths(art)
    full = art / "track_a_full"
    fine_paths = [fine / f"larger_bank_{i + 1}.ubj" for i in range(3)]
    hog_paths = [hog / "boosted_detector.ubj", *(hog / f"boosted_fold_{i + 1}.ubj" for i in range(3))]
    source_files = [
        args.data_dir / "train.csv", coarse / "run.json", coarse / "predictions.csv", fine / "run.json",
        full / "model.joblib", old / "vote_fusion/metrics.json", *fine_paths, *hog_paths, *first,
        *(coarse / name / "foreground.joblib" for name in ("tuning_models", "final_models")),
        *(directory / f"{edge}.joblib" for directory in (*second, *third, *final_edges) for edge in EDGES),
    ]
    config = {
        "schema": 1, "training_photos": len(clean) + len(held), "training_without_tuning_people": len(clean),
        "source_sha256": [digest(path) for path in source_files], "weight_grid": [list(pair) for pair in WEIGHT_GRID],
    }
    manifest = root / "run.json"
    if manifest.exists() and json.loads(manifest.read_text()) != config:
        raise ValueError("The fine combined checkpoints use a different input model or split.")
    save_json(manifest, config)

    folds = np.asarray([fold_by_user[row.user_id] for row in clean + held], dtype=np.int8)
    model = joblib.load(full / "model.joblib")
    settings, colour = model["settings"], model["colour"]
    fine_folds = tuple(map(load_detector, fine_paths))
    fold_refiners = tuple((joblib.load(path), (load_edges(second[i]), load_edges(third[i]))) for i, path in enumerate(first))
    build = dict(detectors=fine_folds, folds=folds, settings=settings, colour=colour, refiners=fold_refiners)
    clean_boxes = feature_shards(root, "tune_fit_candidates", clean, args.workers,
                                partial(rebuild_direct, photos, coarse / "tune_fit_candidates", **build))
    held_boxes = feature_shards(root, "added_candidates", held, args.workers,
                               partial(rebuild_direct, photos, coarse / "added_candidates", **build),
                               start_offset=len(clean))
    if args.prepare_only:
        return

    clean_photos, clean_count = read_candidate_counts(clean_boxes)
    held_photos, held_count = read_candidate_counts(held_boxes)
    all_boxes = clean_boxes + held_boxes
    mining = root / "reranker_mining"
    mining.mkdir(exist_ok=True)
    fold_rankers = tuple(fit_ranker(mining, f"ranker_fold_{i + 1}", clean_boxes, folds, i) for i in range(3))
    negatives = mine_ranker_negatives(mining, all_boxes, folds, fold_rankers, args.workers)
    classifier, scorer = fit_scores(root / "tuning_models", clean_boxes, negatives[:len(clean_boxes)], folds, args.workers)
    foreground = joblib.load(coarse / "tuning_models/foreground.joblib")
    frozen = json.loads((old / "vote_fusion/metrics.json").read_text())
    vote = frozen["geometric_vote_weight"]
    fusion = frozen["minimum_neighbor_iou"], frozen["movement_fraction"]
    fold_detectors = tuple(zip(map(load_detector, hog_paths[1:]), fine_folds, strict=True))
    tune = feature_shards(root, "tuning", tuning, args.workers, partial(
        score_batch, photos, settings, colour, (classifier, scorer, foreground), vote, fusion,
        fold_detectors, fold_refiners, fold_by_user, WEIGHT_GRID, direct_channel_map=FineChannelMap,
    ))
    means = read_arrays(tune, "scores").mean(axis=0)
    winner = int(means.argmax())
    selected = WEIGHT_GRID[winner]
    metadata = {
        "training_photos": len(clean) + len(held), "training_without_tuning_people": len(clean),
        "reranker_contributing_photos": clean_photos + held_photos, "reranker_fit_proposals": clean_count + held_count,
        "tuning_photos": len(tuning), "selected_crop_weight": selected[0], "selected_foreground_weight": selected[1],
        "selected_tuning_mean_iou": float(means[winner]),
        "tuning_best_available_mean_iou": float(read_arrays(tune, "best").mean()),
        "tuning_grid": [
            {"crop_weight": crop, "foreground_weight": fg, "mean_iou": float(mean)}
            for (crop, fg), mean in zip(WEIGHT_GRID, means, strict=True)
        ],
    }
    save_json(root / "tuning_metrics.json", metadata)
    print(f"Tuning mean IoU {means[winner]:.4f}; locked crop weight {selected[0]:g} and foreground weight {selected[1]:g}.",
          flush=True)

    fine_final, windows = fit_final_detector(root, fine, photos, clean, held, args.workers)
    metadata["fine_detector_training_windows"] = windows
    classifier, scorer = fit_scores(root / "final_models", all_boxes, negatives, folds, args.workers)
    foreground = joblib.load(coarse / "final_models/foreground.joblib")
    final_detectors = load_detector(hog_paths[0]), fine_final
    refiner = model["refiners"], tuple(load_edges(path) for path in final_edges)
    saved = saved_test_rows(test, full / "predictions.csv")
    by_id = {row.image_id: row for row in test}
    rows = [by_id[row["image_id"]] for row in saved]
    files = feature_shards(root, "test", rows, args.workers, partial(
        score_batch, photos, settings, colour, (classifier, scorer, foreground), vote, fusion,
        final_detectors, refiner, None, (selected,), direct_channel_map=FineChannelMap,
    ))
    write_results(root, saved, load_predictions(coarse / "predictions.csv"), files, metadata, reference_field="full_iou")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    parser.add_argument("--data-dir", type=Path, default=Path("dataset/track_a_data"))
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--prepare-only", action="store_true", help="Stop after caching the combined training proposals.")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.output_dir is None:
        args.output_dir = args.artifacts / "track_a_fine_combined"
    args.output_dir.mkdir(exist_ok=True)
    with (args.output_dir / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args)


if __name__ == "__main__":
    main()
