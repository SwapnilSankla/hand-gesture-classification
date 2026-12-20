"""Blend the frozen Track A classifier with predicted IoU from the final crop."""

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
from threadpoolctl import threadpool_limits

from .compare_track_a_edge_refinement import EDGES, apply_edge_pass, digest, fit_edge_models, truth_corners
from .compare_track_a_refined_crops import (
    SCORER_TRAIN_PHOTOS, crop_features, fit_scorer, full_model_candidates, read_arrays, reusable_run,
)
from .compare_track_a_rerankers import mean_gain_interval, summarize
from .data import read_annotations, split_by_person
from .full_track_a_candidates import RANK_FEATURES, REFINER_FEATURES
from .refine_track_a_boxes import anchor_corners, ious_for_boxes, refine_boxes
from .rerank_track_a import person_fold_assignments
from .rerank_track_a_rectangles import load_predictions
from .train_track_a import image_path
from .train_track_a_full import SEED, SHARD_PHOTOS, feature_shards, save_json, saved_test_rows


TUNING_PHOTOS = 1000
WEIGHTS = (0.0, 0.0625, 0.125, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0)
CONTEXT_SCALE = 2.0
FAR_CONTEXT_SCALE = 4.0
HOG_FEATURES = REFINER_FEATURES - 8
CONTEXT_FEATURES = HOG_FEATURES + 3
FAR_CONTEXT_FEATURES = 3 * 3 * 9 + 3


def load_edges(directory):
    return tuple(joblib.load(directory / f"{edge}.joblib") for edge in EDGES)


def advance(photo, boxes, features, vectors, colour, edge_models):
    for models in edge_models:
        boxes = apply_edge_pass(boxes, features, models)
        features, = crop_features(photo, (boxes,), vectors, colour)
    return boxes, features


def add_context(photo, boxes, features, vectors, colour, scale=CONTEXT_SCALE):
    margin = (boxes[:, 2:] - boxes[:, :2]) * ((scale - 1) / 2)
    wide = np.clip(np.column_stack((boxes[:, :2] - margin, boxes[:, 2:] + margin)), 0, 1)
    context, = crop_features(photo, (wide,), vectors, colour)
    hog = context[:, :HOG_FEATURES]
    if scale == FAR_CONTEXT_SCALE:
        # Pool each orientation over the same 2/3/2 block groups as the coarse detector HOG.
        blocks = hog.reshape(-1, 7, 7, 9)
        boundaries = (0, 2, 5)
        sizes = np.array([2, 3, 2], dtype=np.float32)
        pooled = np.add.reduceat(np.add.reduceat(blocks, boundaries, axis=1), boundaries, axis=2)
        hog = (pooled / (sizes[:, None] * sizes)[None, :, :, None]).reshape(-1, FAR_CONTEXT_FEATURES - 3)
    return np.column_stack((features, hog, context[:, -3:]))


def training_shard(
    cache, crop_cache, reused, photos, colour, folds, fold_models, start, rows,
    *, context_reference=None, far_reference=None,
):
    name = f"{start:06d}.npz"
    with np.load(cache / name) as source, np.load(reused.get(start, crop_cache / name)) as crops:
        owners = source["owners"]
        if len(owners) != len(crops["targets"]):
            raise ValueError(f"The first-pass crop cache differs at training photo {start}.")
        end = np.searchsorted(owners, start + len(rows))
        owners = owners[:end]
        vectors = source["features"][:end, :REFINER_FEATURES]
        first_features = crops["refined_crop"][:end]
        first_ious = crops["targets"][:end]
        weights = source["weights"][:end]
    raw = anchor_corners(vectors[:, -5:-1].astype(np.float64))
    width = RANK_FEATURES + (CONTEXT_FEATURES if context_reference is not None else 0)
    if far_reference is not None:
        with np.load(far_reference / "training" / name) as prior:
            near_features, near_targets = prior["final_crop"], prior["targets"]
            np.testing.assert_array_equal(weights, prior["weights"])
        width += FAR_CONTEXT_FEATURES
    final_features = np.empty((len(owners), width), dtype=np.float32)
    targets = np.empty(len(owners))
    bounds = np.searchsorted(owners, np.arange(start, start + len(rows) + 1))
    for index, row in enumerate(rows):
        group = slice(bounds[index], bounds[index + 1])
        if group.start == group.stop:
            continue
        model, edge_models = fold_models[folds[start + index]]
        first = refine_boxes(raw[group], vectors[group], model["refiners"])
        truth = truth_corners(np.asarray(row.box))
        if not np.allclose(ious_for_boxes(first, truth), first_ious[group], atol=1e-12, rtol=1e-10):
            raise ValueError(f"The cached first-pass IoUs differ for {row.image_id}.")
        with Image.open(image_path(photos, row)) as photo:
            final, features = advance(photo, first, first_features[group], vectors[group], colour, edge_models)
            if far_reference is not None:
                np.testing.assert_array_equal(features, near_features[group, :RANK_FEATURES])
                features = add_context(photo, final, near_features[group], vectors[group], colour, FAR_CONTEXT_SCALE)
            elif context_reference is not None:
                features = add_context(photo, final, features, vectors[group], colour)
        final_features[group] = features
        targets[group] = ious_for_boxes(final, truth)
    if far_reference is not None:
        np.testing.assert_allclose(targets, near_targets, atol=1e-12, rtol=1e-10)
        np.testing.assert_array_equal(final_features[:, :near_features.shape[1]], near_features)
    elif context_reference is not None:
        with np.load(context_reference / "training" / name) as prior:
            np.testing.assert_array_equal(weights, prior["weights"])
            np.testing.assert_allclose(targets, prior["targets"], atol=1e-12, rtol=1e-10)
            np.testing.assert_array_equal(final_features[:, :RANK_FEATURES], prior["final_crop"])
    return {"final_crop": final_features, "targets": targets, "weights": weights}


def score_shard(photos, models, fold_by_user, scorer, weights, _start, rows, *, context=False, far_context=False):
    scores = np.zeros((len(rows), len(weights) + 1))
    for index, row in enumerate(rows):
        model, edge_models = models[0 if fold_by_user is None else fold_by_user[row.user_id]]
        with Image.open(image_path(photos, row)) as photo:
            candidates = full_model_candidates(photo, model)
            if candidates is None:
                continue
            _, vectors, original, first = candidates
            features, = crop_features(photo, (first,), vectors, model["colour"])
            final, features = advance(photo, first, features, vectors, model["colour"], edge_models)
            if context:
                features = add_context(photo, final, features, vectors, model["colour"])
            if far_context:
                features = add_context(photo, final, features, vectors, model["colour"], FAR_CONTEXT_SCALE)
        classifier = model["ranker"].predict_proba(original)[:, 1]
        predicted = np.clip(scorer.predict(features), 0.0, 1.0)
        chosen = (classifier[:, None] + predicted[:, None] * weights).argmax(axis=0)
        ious = ious_for_boxes(final, truth_corners(np.asarray(row.box)))
        scores[index] = (*ious[chosen], ious.max())
    return {"scores": scores}


def report(root, saved, prior, scores, tuning, weight, train_size, candidate_count, context_reference=None, far_reference=None):
    ids = [(row["image_id"], row["user_id"]) for row in saved]
    if ids != [(row["image_id"], row["user_id"]) for row in prior]:
        raise ValueError("The three-pass results use a different test manifest.")
    expected = [[float(row["third_pass"]), float(row["best_third_pass"])] for row in prior]
    np.testing.assert_allclose(scores[:, [0, -1]], expected, atol=1e-12, rtol=1e-10)
    users = [row["user_id"] for row in saved]
    columns = ("current", "blend", "best_available")
    reference_dir = far_reference or context_reference
    if reference_dir is not None:
        reference_rows = load_predictions(reference_dir / "predictions.csv")
        if ids != [(row["image_id"], row["user_id"]) for row in reference_rows]:
            raise ValueError("The preceding crop scorer uses a different test manifest.")
        reference_columns = ("current", "context_blend", "best_available") if far_reference is not None else columns
        reference = np.asarray([[float(row[key]) for key in reference_columns] for row in reference_rows])
        np.testing.assert_allclose(scores[:, [0, -1]], reference[:, [0, -1]], atol=1e-12, rtol=1e-10)
        scores = np.column_stack((scores[:, 0], reference[:, 1], scores[:, 1:]))
        columns = (
            ("current", "context_blend", "far_context_blend", "best_available")
            if far_reference is not None else ("current", "tight_crop_blend", "context_blend", "best_available")
        )
    metrics = {
        "scorer_training_photos": train_size,
        "scorer_training_candidates": candidate_count,
        "weight_tuning_photos": len(tuning),
        "weight_tuning_mean_iou": [
            {"weight": w, "mean_iou": float(values.mean())}
            for w, values in zip(WEIGHTS, tuning[:, :-1].T, strict=True)
        ],
        "selected_weight": weight,
        "test_photos": len(saved),
        "test_users": len(set(users)),
        **{key: summarize(values) for key, values in zip(columns, scores.T, strict=True)},
        "mean_iou_gain_ci_95_by_user": mean_gain_interval(scores[:, -2] - scores[:, -3], users, SEED),
    }
    temp = root / "predictions.csv.tmp"
    with temp.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("image_id", "user_id", *columns))
        writer.writerows((*identity, *values) for identity, values in zip(ids, scores, strict=True))
    temp.replace(root / "predictions.csv")
    save_json(root / "metrics.json", metrics)
    print(json.dumps(metrics, indent=2), flush=True)


def run(args):
    artifacts, root = args.artifacts, args.output_dir
    full = artifacts / "track_a_full"
    crops = artifacts / "track_a_refined_crops_full"
    second = artifacts / "track_a_edge_refinement"
    third = artifacts / "track_a_edge_refinement_third"
    annotations = args.data_dir / "train.csv"
    prior_config = json.loads((third / "run.json").read_text())
    metadata = json.loads((full / "run.json").read_text())
    if metadata != prior_config["data"] or digest(annotations) != metadata["annotations_sha256"]:
        raise ValueError("The candidate cache belongs to a different training split.")
    train, test = split_by_person(list(read_annotations(annotations)), test_size=0.2, seed=SEED)
    train = Random(SEED).sample(train, len(train))
    if (metadata["seed"], metadata["shard_photos"], metadata["train_photos"]) != (SEED, SHARD_PHOTOS, len(train)):
        raise ValueError("The full-run checkpoint uses a different training order.")
    model_path, test_path = full / "model.joblib", full / "predictions.csv"
    crop_config = {
        "source": str(full.resolve()), "data": metadata, "scorer_training_photos": len(train),
        "model_sha256": digest(model_path), "test_sha256": digest(test_path),
    }
    if json.loads((crops / "run.json").read_text()) != crop_config or any(
        prior_config[key] != value for key, value in crop_config.items()
    ):
        raise ValueError("The corrected crops or third pass use a different model or test manifest.")
    fold_dir, reused = reusable_run(artifacts / "track_a_refined_crops", crop_config)
    fold_dir = fold_dir or crops
    first_paths = [fold_dir / f"refiner_fold_{fold + 1}.joblib" for fold in range(3)]
    if [digest(path) for path in first_paths] != prior_config["fold_refiner_sha256"]:
        raise ValueError("The cached first-pass fold refiners changed.")
    if [digest(second / f"{edge}.joblib") for edge in EDGES] != prior_config["second_pass_sha256"]:
        raise ValueError("The saved second-pass refiner changed.")
    third_paths = [third / f"{edge}.joblib" for edge in EDGES]
    fold_second = [third / f"second_pass_fold_{fold + 1}" for fold in range(3)]
    detector_path = full / "detectors.joblib"
    ranker_paths = [full / f"ranker_fold_{fold + 1}.joblib" for fold in range(3)]
    training = train[:SCORER_TRAIN_PHOTOS]
    training_people = {row.user_id for row in training}
    tuning = Random(SEED).sample([row for row in train if row.user_id not in training_people], TUNING_PHOTOS)
    config = {
        "three_pass": prior_config,
        "third_sha256": [digest(path) for path in third_paths],
        "third_predictions_sha256": digest(third / "predictions.csv"),
        "fold_input_sha256": [
            digest(path) for path in (detector_path, *ranker_paths, *(d / f"{e}.joblib" for d in fold_second for e in EDGES))
        ],
        "training_photos": len(training), "tuning_photos": len(tuning), "weights": list(WEIGHTS),
    }
    reference = args.context_reference if args.context else None
    far_reference = args.far_reference if args.far_context else None
    if reference is not None:
        if json.loads((reference / "run.json").read_text()) != config:
            raise ValueError("The tight-crop run used different input models, photos, or weight grid.")
        config |= {
            "context_scale": CONTEXT_SCALE,
            "tight_predictions_sha256": digest(reference / "predictions.csv"),
            "tight_fold_sha256": [
                digest(reference / f"third_pass_fold_{fold + 1}" / f"{edge}.joblib")
                for fold in range(3) for edge in EDGES
            ],
        }
    if far_reference is not None:
        if json.loads((far_reference / "run.json").read_text()) != config:
            raise ValueError("The 2× context run used different input models, photos, or weights.")
        config |= {"far_context_scale": FAR_CONTEXT_SCALE, "context_predictions_sha256": digest(far_reference / "predictions.csv")}
    checkpoint = root / "run.json"
    if checkpoint.exists() and json.loads(checkpoint.read_text()) != config:
        raise ValueError("The saved reranking checkpoints belong to a different run.")
    save_json(checkpoint, config)
    folds = person_fold_assignments(train, SEED)
    fold_by_user = {row.user_id: int(fold) for row, fold in zip(train, folds, strict=True)}
    third_shards = [third / "training" / f"{start:06d}.npz" for start in range(0, len(train), SHARD_PHOTOS)]
    if reference is not None:
        fold_third = tuple(load_edges(reference / f"third_pass_fold_{fold + 1}") for fold in range(3))
    else:
        targets, owners = (read_arrays(third_shards, key) for key in ("targets", "owners"))
        with threadpool_limits(limits=args.workers, user_api="openmp"):
            fold_third = tuple(
                fit_edge_models(root / f"third_pass_fold_{fold + 1}", third_shards, targets, folds[owners] != fold)
                for fold in range(3)
            )
    full_model = joblib.load(model_path)
    detectors = joblib.load(detector_path)
    fold_models = tuple(
        (
            full_model | {"detector": detectors[fold + 1], "ranker": joblib.load(ranker_paths[fold]),
                          "refiners": joblib.load(first_paths[fold])},
            (load_edges(fold_second[fold]), fold_third[fold]),
        )
        for fold in range(3)
    )
    photos = args.data_dir / "photos/train"
    shards = feature_shards(root, "training", training, args.workers, partial(
        training_shard, full / "candidates", crops / "training", reused, photos, full_model["colour"], folds, fold_models,
        context_reference=reference, far_reference=far_reference,
    ))
    targets, weights = (read_arrays(shards, key) for key in ("targets", "weights"))
    with threadpool_limits(limits=args.workers, user_api="openmp"):
        scorer = fit_scorer(root, "final_crop", shards, targets, weights)
    tuning_shards = feature_shards(root, "tuning", tuning, args.workers, partial(
        score_shard, photos, fold_models, fold_by_user, scorer, np.asarray(WEIGHTS),
        context=args.context, far_context=args.far_context,
    ))
    tuning_scores = read_arrays(tuning_shards, "scores")
    weight = WEIGHTS[int(tuning_scores[:, :-1].mean(axis=0).argmax())]
    print(f"Selected blend weight {weight:g} on the tuning users.", flush=True)
    saved = saved_test_rows(test, test_path)
    by_id = {row.image_id: row for row in test}
    test_rows = [by_id[row["image_id"]] for row in saved]
    inference = ((full_model, (load_edges(second), load_edges(third))),)
    test_shards = feature_shards(root, "test", test_rows, args.workers, partial(
        score_shard, photos, inference, None, scorer, np.asarray((0.0, weight)),
        context=args.context, far_context=args.far_context,
    ))
    report(root, saved, load_predictions(third / "predictions.csv"), read_arrays(test_shards, "scores"),
           tuning_scores, weight, len(training), len(targets), context_reference=reference, far_reference=far_reference)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("dataset/track_a_data"))
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--context", action="store_true", help="Add features from a 2× crop around the final box.")
    parser.add_argument("--context-reference", type=Path)
    parser.add_argument("--far-context", action="store_true", help="Add coarse 4× context alongside the 2× crop.")
    parser.add_argument("--far-reference", type=Path)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if args.far_context:
        args.context = True
    if args.far_reference is None:
        args.far_reference = args.artifacts / "track_a_final_crop_context"
    if args.output_dir is None:
        name = "track_a_final_crop_far" if args.far_context else (
            "track_a_final_crop_context" if args.context else "track_a_final_crop_blend"
        )
        args.output_dir = args.artifacts / name
    if args.context_reference is None:
        args.context_reference = args.artifacts / "track_a_final_crop_blend"
    if args.context and args.output_dir.resolve() == args.context_reference.resolve():
        parser.error("Use a separate output directory from the tight-crop baseline.")
    if args.far_context and args.output_dir.resolve() == args.far_reference.resolve():
        parser.error("Use a separate output directory from the 2× context baseline.")
    if args.workers < 1:
        parser.error("The number of workers must be positive.")
    if (args.output_dir / "run.json").exists() and "three_pass" not in json.loads((args.output_dir / "run.json").read_text()):
        parser.error("Use a separate output directory from the saved input runs.")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args)


if __name__ == "__main__":
    main()
