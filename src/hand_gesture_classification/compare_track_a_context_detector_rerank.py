"""Refit Track A box ranking on person-held-out contextual-detector proposals."""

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
from joblib import Parallel, delayed, parallel_config
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits
from xgboost import Booster

from .compare_track_a_detector_context import (
    ContextMap, FEATURE_WIDTH, HOG_WIDTH, TRAIN_PHOTOS, initial_shard, negative_bank, scan,
)
from .compare_track_a_boosted_detector import boosted_scan
from .compare_track_a_edge_refinement import EDGES, digest, truth_corners
from .compare_track_a_final_crop_blend import TUNING_PHOTOS, WEIGHTS, add_context, advance, load_edges
from .compare_track_a_refined_crops import crop_features, fit_scorer, read_arrays
from .compare_track_a_rerankers import mean_gain_interval, summarize
from .color_contours import candidate_colour_cues
from .data import read_annotations, split_by_person
from .detection import non_maximum_suppression
from .full_track_a_candidates import RANK_FEATURES, square_mask
from .refine_track_a_boxes import ious_for_boxes, refine_boxes
from .rerank_track_a import person_fold_assignments, ranking_features
from .rerank_track_a_rectangles import (
    anchors_from_corners, expanded_candidates, load_predictions, rectangle_features, rectangular_proposals,
    weighted_rectangle_samples,
)
from .train_track_a import image_path
from .train_track_a_full import (
    SEED, feature_shards, fit_detector, fit_ranker, mine_ranker_negatives, save_json, saved_test_rows,
)


def fold_negatives(photos, models, folds, start, rows):
    batches, model_ids = [], []
    for index, row in enumerate(rows, start=start):
        eligible = [fold for fold in range(3) if fold != folds[index]]
        selectors = tuple(model for fold in eligible for model in models[fold])
        with Image.open(image_path(photos, row)) as photo:
            context = ContextMap(photo)
            truth = truth_corners(np.asarray(row.box)) * (*photo.size, *photo.size)
            windows = scan(photo, selectors, context)
            for position, fold in enumerate(eligible):
                mined = negative_bank(windows[2 * position:2 * position + 2], context, truth)
                batches.append(mined)
                model_ids.extend([fold + 1] * len(mined))
    features = np.concatenate(batches)
    return {"features": features, "labels": np.full(len(features), -1, dtype=np.int8),
            "models": np.asarray(model_ids, dtype=np.int8)}


def fit_preliminary(root, files, folds, fold):
    return tuple(
        fit_detector(root / f"preliminary_{name}_{fold + 1}.joblib", files, [], folds, fold + 1, None, width)
        for name, width in (("hog", HOG_WIDTH), ("context", FEATURE_WIDTH))
    )


def fit_fold_detectors(root, photos, training, folds, workers):
    base = feature_shards(root, "detector_features", training, workers, partial(initial_shard, photos, keep_owners=True))
    with parallel_config(backend="loky", inner_max_num_threads=1):
        with Parallel(n_jobs=min(workers, 3)) as parallel:
            preliminary = tuple(
                parallel(delayed(fit_preliminary)(root, base, folds, fold) for fold in range(3))
            )
    mined = feature_shards(root, "detector_negatives", training, workers, partial(fold_negatives, photos, preliminary, folds))
    with parallel_config(backend="loky", inner_max_num_threads=1):
        with Parallel(n_jobs=min(workers, 3)) as parallel:
            return tuple(parallel(
                delayed(fit_detector)(
                    root / f"detector_context_fold_{fold + 1}.joblib", base, mined, folds, fold + 1,
                    preliminary[fold][1], FEATURE_WIDTH,
                )
                for fold in range(3)
            ))


def shortlist(photo, detector, settings):
    context = ContextMap(photo)
    if isinstance(detector, Booster):
        windows = boosted_scan(photo, detector, context)
    else:
        windows, = scan(photo, (detector,), context)
    return non_maximum_suppression(windows, iou_threshold=settings["nms_iou"], limit=settings["shortlist_limit"])


def candidate_shard(photos, detectors, folds, settings, colour, refiners, start, rows):
    original, final, ious, targets, weights, owners, square_counts = [], [], [], [], [], [], []
    for index, row in enumerate(rows, start=start):
        fold = folds[index]
        truth = truth_corners(np.asarray(row.box))
        with Image.open(image_path(photos, row)) as photo:
            windows = shortlist(photo, detectors[fold], settings)
            if not windows:
                continue
            square = ranking_features(windows, photo.size, settings["hog_grid"])
            boxes = np.asarray([window.box for window in windows]) / (*photo.size, *photo.size)
            rectangles, origins, ratios = rectangular_proposals(anchors_from_corners(boxes))
            overlaps = ious_for_boxes(rectangles, truth)
            keep, sample_weights = weighted_rectangle_samples(overlaps, SEED + index)
            rect_vectors = rectangle_features(photo.convert("L"), rectangles[keep], square[origins[keep]], ratios[keep])
            vectors = np.concatenate((np.column_stack((square, np.ones(len(square), dtype=np.float32))), rect_vectors))
            raw = np.concatenate((boxes, rectangles[keep]))
            raw_features = np.column_stack((vectors, candidate_colour_cues(photo, raw, colour)))
            first_models, edge_models = refiners[fold]
            first = refine_boxes(raw, vectors, first_models)
            appearance, = crop_features(photo, (first,), vectors, colour)
            refined, appearance = advance(photo, first, appearance, vectors, colour, edge_models)
            final_features = add_context(photo, refined, appearance, vectors, colour)
        original.append(raw_features)
        final.append(final_features)
        ious.append(np.concatenate((ious_for_boxes(boxes, truth), overlaps[keep])))
        targets.append(ious_for_boxes(refined, truth))
        weights.append(np.r_[np.ones(len(square)), sample_weights])
        owners.append(np.full(len(raw), index, dtype=np.int32))
        square_counts.append(len(square))
    return {
        "features": np.concatenate(original) if original else np.empty((0, RANK_FEATURES), dtype=np.float32),
        "final_crop": np.concatenate(final) if final else np.empty((0, 896), dtype=np.float32),
        "ious": np.concatenate(ious) if ious else np.empty(0),
        "targets": np.concatenate(targets) if targets else np.empty(0),
        "weights": np.concatenate(weights) if weights else np.empty(0),
        "owners": np.concatenate(owners) if owners else np.empty(0, dtype=np.int32),
        "square": square_mask(square_counts, [len(part) for part in ious]),
    }


def scored_candidates(photos, detector, settings, colour, refiner, ranker, context, row):
    with Image.open(image_path(photos, row)) as photo:
        selected_detector = detector[row.user_id] if isinstance(detector, dict) else detector
        windows = shortlist(photo, selected_detector, settings)
        if not windows:
            return None
        square = ranking_features(windows, photo.size, settings["hog_grid"])
        boxes = np.asarray([window.box for window in windows]) / (*photo.size, *photo.size)
        raw, vectors, original, _ = expanded_candidates(photo, boxes, square, colour)
        first, edges = refiner if isinstance(refiner, tuple) else refiner[row.user_id]
        initial = refine_boxes(raw, vectors, first)
        appearance, = crop_features(photo, (initial,), vectors, colour)
        final, appearance = advance(photo, initial, appearance, vectors, colour, edges)
        appearance = add_context(photo, final, appearance, vectors, colour)
    return final, vectors[:, -8], vectors[:, -6], ranker.predict_proba(original)[:, 1], np.clip(context.predict(appearance), 0, 1)


def score_batch(photos, detector, settings, colour, refiner, ranker, context, weights, _start, rows, *, fixed_blend=None):
    scores = np.zeros((len(rows), len(weights) + 1))
    for index, row in enumerate(rows):
        candidates = scored_candidates(photos, detector, settings, colour, refiner, ranker, context, row)
        if candidates is None:
            continue
        final, detector_margins, _, hog_scores, predicted = candidates
        if fixed_blend is None:
            scores_by_box = hog_scores[:, None] + predicted[:, None] * weights
        else:
            existing = hog_scores + fixed_blend * predicted
            detector_rank = (rankdata(detector_margins, method="average") - 1) / max(1, len(detector_margins) - 1)
            scores_by_box = existing[:, None] + detector_rank[:, None] * weights
        selected = scores_by_box.argmax(axis=0)
        overlaps = ious_for_boxes(final, truth_corners(np.asarray(row.box)))
        scores[index] = (*overlaps[selected], overlaps.max())
    return {"scores": scores}


def report(root, saved, old, pilot, scored, tuning, weight, training_boxes):
    ids = [(row["image_id"], row["user_id"]) for row in saved]
    if any(ids != [(row["image_id"], row["user_id"]) for row in source] for source in (old, pilot)):
        raise ValueError("The test manifest differs from the previous experiments.")
    baseline = np.asarray([float(row["context_blend"]) for row in old])
    oracle = np.asarray([float(row["context_best_refined"]) for row in pilot])
    new, best = scored.T
    np.testing.assert_allclose(best, oracle, atol=1e-12, rtol=1e-10)
    users = [row["user_id"] for row in saved]
    metrics = {
        "training_photos": TRAIN_PHOTOS, "training_candidates": training_boxes, "tuning_photos": len(tuning),
        "tuning_mean_iou": dict(zip(map(str, WEIGHTS), tuning[:, :-1].mean(axis=0).tolist(), strict=True)),
        "selected_weight": weight, "test_photos": len(saved), "test_users": len(set(users)),
        "existing_blend": summarize(baseline), "new_detector_blend": summarize(new), "best_available": summarize(best),
        "mean_iou_gain_ci_95_by_user": mean_gain_interval(new - baseline, users, SEED),
    }
    temp = root / "predictions.csv.tmp"
    with temp.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("image_id", "user_id", "existing_blend", "new_detector_blend", "best_available"))
        writer.writerows((*identity, a, b, c) for identity, a, b, c in zip(ids, baseline, new, best, strict=True))
    temp.replace(root / "predictions.csv")
    save_json(root / "metrics.json", metrics)
    print(json.dumps(metrics, indent=2), flush=True)


def run(args):
    art, root = args.artifacts, args.output_dir
    full, second, third, pilot, old = (art / name for name in (
        "track_a_full", "track_a_edge_refinement", "track_a_edge_refinement_third",
        "track_a_detector_context", "track_a_final_crop_context",
    ))
    annotation = args.data_dir / "train.csv"
    full_path, test_path, detector_path = full / "model.joblib", full / "predictions.csv", pilot / "detector_context.joblib"
    base = json.loads((third / "run.json").read_text())
    pilot_config = json.loads((pilot / "run.json").read_text())
    context_config = json.loads((old / "run.json").read_text())
    fold_root = art / "track_a_refined_crops"
    edge_root = art / "track_a_final_crop_blend"
    first_paths = [fold_root / f"refiner_fold_{i + 1}.joblib" for i in range(3)]
    second_dirs = [third / f"second_pass_fold_{i + 1}" for i in range(3)]
    third_dirs = [edge_root / f"third_pass_fold_{i + 1}" for i in range(3)]
    if (
        digest(annotation) != base["data"]["annotations_sha256"]
        or digest(full_path) != base["model_sha256"] or digest(test_path) != base["test_sha256"]
        or pilot_config["reference"] != base or context_config["three_pass"] != base
        or pilot_config["training_photos"] != TRAIN_PHOTOS
        or [digest(p) for p in first_paths] != base["fold_refiner_sha256"]
        or [digest(d / f"{e}.joblib") for d in third_dirs for e in EDGES] != context_config["tight_fold_sha256"]
        or [digest(second / f"{edge}.joblib") for edge in EDGES] != base["second_pass_sha256"]
        or [digest(third / f"{edge}.joblib") for edge in EDGES] != pilot_config["third_refiner_sha256"]
    ):
        raise ValueError("The saved detector, refiners, or test data differ from the earlier experiments.")
    config = {
        "pilot": pilot_config, "context_detector_sha256": digest(detector_path),
        "pilot_predictions_sha256": digest(pilot / "predictions.csv"),
        "old_blend_predictions_sha256": digest(old / "predictions.csv"),
        "fold_second_sha256": [digest(d / f"{e}.joblib") for d in second_dirs for e in EDGES],
        "fold_third_sha256": context_config["tight_fold_sha256"],
        "tuning_photos": TUNING_PHOTOS, "weight_grid": list(WEIGHTS),
    }
    checkpoint = root / "run.json"
    if checkpoint.exists() and json.loads(checkpoint.read_text()) != config:
        raise ValueError("The output contains checkpoints for a different comparison.")
    save_json(checkpoint, config)
    train, test = split_by_person(list(read_annotations(annotation)), test_size=0.2, seed=SEED)
    training = Random(SEED).sample(train, TRAIN_PHOTOS)
    full_training = Random(SEED).sample(train, len(train))
    fold_by_user = {
        row.user_id: int(fold)
        for row, fold in zip(full_training, person_fold_assignments(full_training, SEED), strict=True)
    }
    folds = np.asarray([fold_by_user[row.user_id] for row in training])
    photos = args.data_dir / "photos/train"
    fold_detectors = fit_fold_detectors(root, photos, training, folds, args.workers)
    if args.detectors_only:
        return
    model = joblib.load(full_path)
    detector = joblib.load(detector_path)
    settings, colour = model["settings"], model["colour"]
    fold_refiners = tuple(
        (joblib.load(path), (load_edges(second_dirs[i]), load_edges(third_dirs[i])))
        for i, path in enumerate(first_paths)
    )
    candidates = feature_shards(root, "candidates", training, args.workers, partial(
        candidate_shard, photos, fold_detectors, folds, settings, colour, fold_refiners,
    ))
    rankers = tuple(fit_ranker(root, f"ranker_fold_{fold + 1}", candidates, folds, fold) for fold in range(3))
    mined = mine_ranker_negatives(root, candidates, folds, rankers, args.workers)
    classifier = fit_ranker(root, "ranker", candidates, folds, mined=mined)
    targets, weights = (read_arrays(candidates, key) for key in ("targets", "weights"))
    with threadpool_limits(limits=args.workers, user_api="openmp"):
        context = fit_scorer(root, "final_crop", candidates, targets, weights)
    people = {row.user_id for row in training}
    tuning = Random(SEED).sample([row for row in train if row.user_id not in people], TUNING_PHOTOS)
    tuning_models = {row.user_id: fold_refiners[fold_by_user[row.user_id]] for row in tuning}
    tuning_shards = feature_shards(root, "tuning", tuning, args.workers, partial(
        score_batch, photos, detector, settings, colour, tuning_models, classifier, context, np.asarray(WEIGHTS),
    ))
    tuning_scores = read_arrays(tuning_shards, "scores")
    weight = WEIGHTS[int(tuning_scores[:, :-1].mean(axis=0).argmax())]
    print(f"Selected blend weight {weight:g} on the separate tuning users.", flush=True)
    saved = saved_test_rows(test, test_path)
    by_id = {row.image_id: row for row in test}
    rows = [by_id[row["image_id"]] for row in saved]
    refiner = (model["refiners"], (load_edges(second), load_edges(third)))
    files = feature_shards(root, "test", rows, args.workers, partial(
        score_batch, photos, detector, settings, colour, refiner, classifier, context, np.asarray([weight]),
    ))
    report(root, saved, load_predictions(old / "predictions.csv"), load_predictions(pilot / "predictions.csv"),
           read_arrays(files, "scores"), tuning_scores, weight, len(targets))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("dataset/track_a_data"))
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--detectors-only", action="store_true", help="Stop once the held-out proposal detectors are saved.")
    args = parser.parse_args()
    if args.output_dir is None:
        args.output_dir = args.artifacts / "track_a_context_detector_rerank"
    if args.workers < 1:
        parser.error("The number of workers must be positive.")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args)


if __name__ == "__main__":
    main()
