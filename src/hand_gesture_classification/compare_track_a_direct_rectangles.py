"""Compare a boosted detector that scores rectangular windows directly."""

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

from .color_contours import candidate_colour_cues
from .compare_track_a_boosted_detector import fit_detector
from .compare_track_a_boosted_rerank import load_detector
from .compare_track_a_context_detector_rerank import shortlist
from .compare_track_a_detector_context import TRAIN_PHOTOS
from .compare_track_a_edge_refinement import EDGES, digest, truth_corners
from .compare_track_a_final_crop_blend import WEIGHTS, add_context, advance, load_edges
from .compare_track_a_refined_crops import crop_features, fit_scorer, read_arrays
from .compare_track_a_rerankers import mean_gain_interval, summarize
from .compare_track_a_vote_fusion import fuse_candidate, fusion_inputs, paired_threshold, vote_scores
from .data import read_annotations, split_by_person
from .detection import WINDOW_SIZE
from .full_track_a_candidates import RANK_FEATURES
from .refine_track_a_boxes import ious_for_boxes, refine_boxes
from .rerank_track_a import person_fold_assignments
from .rerank_track_a_rectangles import load_predictions, rectangle_features
from .track_a_direct_rectangles import (
    DIRECT_STRIDE, DIRECT_WIDTH, PRESCREEN_PER_TEMPLATE, RATIOS,
    ChannelMap, detector_samples, mined_samples, ranked_nms, scan_rectangles,
)
from .train_track_a import image_path
from .train_track_a_full import SEED, SHARD_PHOTOS, feature_shards, fit_ranker, mine_ranker_negatives, save_json, saved_test_rows


MINER_ROUNDS = 80
MINING_PHOTOS = 768
TOP_K = (5, 50)


def refinement_paths(art):
    edge_root = art / "track_a_edge_refinement_third"
    first = [art / "track_a_refined_crops" / f"refiner_fold_{i + 1}.joblib" for i in range(3)]
    second = [edge_root / f"second_pass_fold_{i + 1}" for i in range(3)]
    third = [art / "track_a_final_crop_blend" / f"third_pass_fold_{i + 1}" for i in range(3)]
    return first, second, third, (art / "track_a_edge_refinement", edge_root)


def direct_shortlist(photo, detector, settings, *, channel_map=ChannelMap):
    if min(photo.size) < WINDOW_SIZE:
        return np.empty((0, 4)), np.empty(0)
    boxes, margins = scan_rectangles(photo, channel_map(photo), detector)
    keep = ranked_nms(boxes, margins, settings["nms_iou"], settings["shortlist_limit"])
    return boxes[keep], margins[keep]


def coverage_shard(photos, baseline, pilot, detectors, fold_by_user, settings, _start, rows):
    coverage, proposal_boxes, proposal_margins, counts = [], [], [], []
    for row in rows:
        fold = fold_by_user[row.user_id]
        truth = truth_corners(np.asarray(row.box))
        with Image.open(image_path(photos, row)) as photo:
            current = np.asarray([window.box for window in shortlist(photo, baseline[fold], settings)]).reshape(-1, 4)
            small = np.asarray([window.box for window in shortlist(photo, pilot[fold], settings)]).reshape(-1, 4)
            boxes, margins = direct_shortlist(photo, detectors[fold], settings)
        unit = (*photo.size, *photo.size)
        overlaps = [ious_for_boxes(candidates, truth) for candidates in (current / unit, small / unit, boxes)]
        coverage.append([[values[:k].max(initial=0) for k in TOP_K] for values in overlaps])
        proposal_boxes.append(boxes)
        proposal_margins.append(margins)
        counts.append(len(boxes))
    return {
        "coverage": np.asarray(coverage), "boxes": np.concatenate(proposal_boxes),
        "margins": np.concatenate(proposal_margins), "counts": np.asarray(counts),
    }


def rectangle_vectors(photo, boxes, margins, indices=None):
    if indices is None:
        indices = np.arange(len(boxes))
    boxes = boxes[indices]
    size = (boxes[:, 2:] - boxes[:, :2]) * photo.size
    ratios = size[:, 0] / size[:, 1]
    selected = margins[indices]
    seeds = np.column_stack((selected, margins[0] - selected, indices, np.zeros((len(boxes), 4))))
    return rectangle_features(photo.convert("L"), boxes, seeds, ratios)


def before_last_refiner(photo, boxes, vectors, colour, refiners):
    first, edges = refiners
    initial = refine_boxes(boxes, vectors, first)
    appearance, = crop_features(photo, (initial,), vectors, colour)
    return advance(photo, initial, appearance, vectors, colour, edges[:-1])


def refined_crops(photo, boxes, vectors, colour, refiners):
    original = np.column_stack((vectors, candidate_colour_cues(photo, boxes, colour)))
    intermediate, appearance = before_last_refiner(photo, boxes, vectors, colour, refiners)
    refined, appearance = advance(photo, intermediate, appearance, vectors, colour, refiners[1][-1:])
    return original, refined, add_context(photo, refined, appearance, vectors, colour)


def crop_candidates(photo, boxes, margins, colour, refiners):
    return refined_crops(photo, boxes, rectangle_vectors(photo, boxes, margins), colour, refiners)


def candidate_shard(photos, detectors, folds, settings, colour, refiners, start, rows):
    original, appearance, before, after, owners = [], [], [], [], []
    for index, row in enumerate(rows, start=start):
        fold = folds[index]
        truth = truth_corners(np.asarray(row.box))
        with Image.open(image_path(photos, row)) as photo:
            boxes, margins = direct_shortlist(photo, detectors[fold], settings)
            if not len(boxes):
                continue
            raw_features, refined, crop_features_after = crop_candidates(photo, boxes, margins, colour, refiners[fold])
        original.append(raw_features)
        appearance.append(crop_features_after)
        before.append(ious_for_boxes(boxes, truth))
        after.append(ious_for_boxes(refined, truth))
        owners.append(np.full(len(boxes), index, dtype=np.int32))
    count = sum(map(len, owners))
    return {
        "features": np.concatenate(original) if count else np.empty((0, RANK_FEATURES), dtype=np.float32),
        "final_crop": np.concatenate(appearance) if count else np.empty((0, 896), dtype=np.float32),
        "ious": np.concatenate(before) if count else np.empty(0),
        "targets": np.concatenate(after) if count else np.empty(0),
        "owners": np.concatenate(owners) if count else np.empty(0, dtype=np.int32),
        "weights": np.ones(count), "square": np.ones(count, dtype=bool),
    }


def score_shard(photos, detector, settings, colour, refiners, ranker, scorer, vote_weight, fusion_setting,
                weights, tuning_cache, fold_by_user, start, rows):
    scores = np.zeros((len(rows), len(weights) + 1))
    choices = np.zeros((len(rows), len(weights), 4))
    if tuning_cache is not None:
        with np.load(tuning_cache / f"{start:06d}.npz") as shard:
            splits = np.cumsum(shard["counts"])[:-1]
            cached = list(zip(np.split(shard["boxes"], splits), np.split(shard["margins"], splits), strict=True))
    for i, row in enumerate(rows):
        truth = truth_corners(np.asarray(row.box))
        with Image.open(image_path(photos, row)) as photo:
            if tuning_cache is None:
                boxes, margins = direct_shortlist(photo, detector, settings)
                models = refiners
            else:
                boxes, margins = cached[i]
                models = refiners[fold_by_user[row.user_id]]
            if not len(boxes):
                continue
            raw, refined, appearance = crop_candidates(photo, boxes, margins, colour, models)
        classifier = ranker.predict_proba(raw)[:, 1]
        context = np.clip(scorer.predict(appearance), 0, 1)
        seeds = np.arange(len(boxes))
        candidates = np.column_stack((refined, margins, seeds, classifier, context))
        for column, weight in enumerate(weights):
            votes, voters = vote_scores(candidates, weight, vote_weight)
            final = fuse_candidate(refined, seeds, voters, int(votes.argmax()), (fusion_setting,))[0]
            choices[i, column] = final
            scores[i, column] = ious_for_boxes(final[None, :], truth)[0]
        scores[i, -1] = ious_for_boxes(refined, truth).max()
    return {"scores": scores, "boxes": choices}


def fit_direct_models(root, photos, training, folds, workers):
    base = feature_shards(root, "detector_samples", training, workers, partial(detector_samples, photos))
    configs = [(0, -1), *((fold + 1, fold) for fold in range(3))]
    models, windows = [], []
    for model_index, excluded in configs:
        path = root / f"detector_{model_index}.ubj"
        folder = f"detector_negatives_{model_index}"
        allowed = [row for row, fold in zip(training, folds, strict=True) if fold != excluded]
        mining = Random(SEED).sample(allowed, min(MINING_PHOTOS, len(allowed)))
        if path.is_file():
            negatives = [root / folder / f"{start:06d}.npz" for start in range(0, len(mining), SHARD_PHOTOS)]
            if not all(file.is_file() for file in negatives):
                raise ValueError(f"The saved detector has no hard-negative cache: {path}")
        else:
            preliminary, _ = fit_detector(
                root / f"preliminary_{model_index}.ubj", base, workers, folds=folds, excluded=excluded,
                feature_width=DIRECT_WIDTH, rounds=MINER_ROUNDS,
            )
            negatives = feature_shards(root, folder, mining, workers, partial(
                mined_samples, photos, model_index, preliminary,
            ))
        model, count = fit_detector(path, base + negatives, workers, folds=folds, excluded=excluded,
                                    feature_width=DIRECT_WIDTH)
        models.append(model)
        windows.append(count)
    return models[0], tuple(models[1:]), windows


def report(root, saved, previous, scores, boxes, additional):
    identities = [(row["image_id"], row["user_id"]) for row in saved]
    if identities != [(row["image_id"], row["user_id"]) for row in previous]:
        raise ValueError("The direct-rectangle run differs from the saved test manifest.")
    baseline = np.asarray([float(row["fusion_iou"]) for row in previous])
    selected, best = scores.T
    metrics = additional | {
        "test_photos": len(scores),
        "reference_mean_iou": float(baseline.mean()),
        "direct_mean_iou": float(selected.mean()),
        "direct_best_refined_mean_iou": float(best.mean()),
        "mean_iou_gain_ci_95_by_user": mean_gain_interval(selected - baseline, [user for _, user in identities], SEED),
        "iou_at_least_0_5": paired_threshold(baseline, selected, 0.5, label="direct"),
        "iou_at_least_0_75": paired_threshold(baseline, selected, 0.75, label="direct"),
    }
    temporary = root / "predictions.csv.tmp"
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("image_id", "user_id", "fusion_iou", "direct_iou", "best_refined_iou",
                         "left", "top", "right", "bottom"))
        writer.writerows(
            (*identity, *ious, *box)
            for identity, ious, box in zip(identities, np.column_stack((baseline, scores)), boxes, strict=True)
        )
    temporary.replace(root / "predictions.csv")
    save_json(root / "metrics.json", metrics)
    print(json.dumps(metrics, indent=2), flush=True)


def run(args):
    root, art = args.output_dir, args.artifacts
    previous_root = art / "track_a_boosted_rerank_full_30000"
    _, tuning, test = fusion_inputs(args.data_dir, previous_root)
    annotation = args.data_dir / "train.csv"
    train, _ = split_by_person(list(read_annotations(annotation)), test_size=0.2, seed=SEED)
    training = Random(SEED).sample(train, TRAIN_PHOTOS)
    permutation = Random(SEED).sample(train, len(train))
    fold_by_user = {
        row.user_id: int(fold) for row, fold in zip(permutation, person_fold_assignments(permutation, SEED), strict=True)
    }
    folds = np.asarray([fold_by_user[row.user_id] for row in training])
    if {row.user_id for row in training} & {row.user_id for row in tuning}:
        raise ValueError("The detector training and tuning users must be disjoint.")

    full = art / "track_a_full"
    first, second, third, final_edges = refinement_paths(art)
    baseline_paths = [art / "track_a_boosted_rerank_full" / f"boosted_fold_{i + 1}.ubj" for i in range(3)]
    pilot_paths = [art / "track_a_boosted_rerank" / f"boosted_fold_{i + 1}.ubj" for i in range(3)]
    reference = previous_root / "vote_fusion"
    source_files = [
        annotation, full / "model.joblib", reference / "metrics.json", reference / "predictions.csv",
        *first, *baseline_paths, *pilot_paths,
        *(directory / f"{edge}.joblib" for directory in (*second, *third, *final_edges) for edge in EDGES),
    ]
    config = {
        "schema": 1, "training_photos": TRAIN_PHOTOS, "mining_photos_per_model": MINING_PHOTOS,
        "ratios": list(RATIOS), "stride": DIRECT_STRIDE, "features": DIRECT_WIDTH,
        "prescreen_per_template": PRESCREEN_PER_TEMPLATE,
        "source_sha256": [digest(path) for path in source_files],
    }
    manifest = root / "run.json"
    if manifest.exists() and json.loads(manifest.read_text()) != config:
        raise ValueError("The existing checkpoints belong to a different direct-rectangle run.")
    save_json(manifest, config)
    photos = args.data_dir / "photos/train"

    detector, detectors, windows = fit_direct_models(root, photos, training, folds, args.workers)
    model = joblib.load(full / "model.joblib")
    settings, colour = model["settings"], model["colour"]
    coverage_files = feature_shards(root, "coverage", tuning, args.workers, partial(
        coverage_shard, photos, tuple(map(load_detector, baseline_paths)), tuple(map(load_detector, pilot_paths)),
        detectors, fold_by_user, settings,
    ))
    covered = read_arrays(coverage_files, "coverage")
    coverage_report = {
        name: {f"top_{k}": summarize(values[:, column]) for column, k in enumerate(TOP_K)}
        for name, values in zip(("current_full_hog", "pilot_10000_hog", "direct_rectangles"),
                                covered.transpose(1, 0, 2), strict=True)
    }
    save_json(root / "coverage_metrics.json", coverage_report)
    print(json.dumps(coverage_report, indent=2), flush=True)

    refiners = tuple((joblib.load(path), (load_edges(second[i]), load_edges(third[i]))) for i, path in enumerate(first))
    candidates = feature_shards(root, "candidates", training, args.workers, partial(
        candidate_shard, photos, detectors, folds, settings, colour, refiners,
    ))
    fold_rankers = tuple(fit_ranker(root, f"ranker_fold_{i + 1}", candidates, folds, i) for i in range(3))
    negatives = mine_ranker_negatives(root, candidates, folds, fold_rankers, args.workers)
    ranker = fit_ranker(root, "ranker", candidates, folds, mined=negatives)
    targets, weights = (read_arrays(candidates, key) for key in ("targets", "weights"))
    with threadpool_limits(limits=args.workers, user_api="openmp"):
        scorer = fit_scorer(root, "final_crop", candidates, targets, weights)
    prior = json.loads((reference / "metrics.json").read_text())
    vote_weight = prior["geometric_vote_weight"]
    fusion_setting = prior["minimum_neighbor_iou"], prior["movement_fraction"]
    tune_files = feature_shards(root, "tuning", tuning, args.workers, partial(
        score_shard, photos, detectors, settings, colour, refiners, ranker, scorer, vote_weight, fusion_setting,
        WEIGHTS, root / "coverage", fold_by_user,
    ))
    tune = read_arrays(tune_files, "scores")[:, :-1].mean(axis=0)
    weight = WEIGHTS[int(tune.argmax())]
    additional = {
        "detector_training_photos": len(training), "detector_training_windows": windows,
        "reranker_training_photos": len(training), "reranker_training_candidates": len(targets),
        "tuning_photos": len(tuning), "tuning_coverage": coverage_report,
        "tuning_mean_iou": dict(zip(map(str, WEIGHTS), tune.tolist(), strict=True)),
        "selected_blend_weight": weight,
    }
    save_json(root / "tuning_metrics.json", additional)
    print(f"Selected blend weight {weight:g} on tuning; mean IoU {tune.max():.4f}.", flush=True)

    saved = saved_test_rows(test, full / "predictions.csv")
    by_id = {row.image_id: row for row in test}
    test_rows = [by_id[row["image_id"]] for row in saved]
    refiner = (model["refiners"], tuple(load_edges(path) for path in final_edges))
    test_files = feature_shards(root, "test", test_rows, args.workers, partial(
        score_shard, photos, detector, settings, colour, refiner, ranker, scorer, vote_weight, fusion_setting,
        (weight,), None, fold_by_user,
    ))
    report(root, saved, load_predictions(reference / "predictions.csv"), read_arrays(test_files, "scores"),
           read_arrays(test_files, "boxes")[:, 0], additional)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("dataset/track_a_data"))
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.output_dir is None:
        args.output_dir = args.artifacts / "track_a_direct_rectangles"
    args.output_dir.mkdir(exist_ok=True)
    with (args.output_dir / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args)


if __name__ == "__main__":
    main()
