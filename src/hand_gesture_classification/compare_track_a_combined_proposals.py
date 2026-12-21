"""Refit Track A ranking on HOG and direct rectangle proposals within a shared budget."""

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
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits

from .compare_track_a_boosted_rerank import load_detector
from .compare_track_a_challenger import challenger_trial
from .compare_track_a_context_detector_rerank import shortlist
from .compare_track_a_detector_context import TRAIN_PHOTOS
from .compare_track_a_direct_rectangles import direct_shortlist, rectangle_vectors, refined_crops, refinement_paths
from .compare_track_a_edge_refinement import EDGES, digest, truth_corners
from .compare_track_a_final_crop_blend import WEIGHTS, load_edges
from .compare_track_a_foreground import foreground_trial
from .compare_track_a_graded_ranker import graded_trial
from .compare_track_a_last_refiner import last_refiner_trial
from .compare_track_a_refined_crops import fit_scorer, read_arrays
from .compare_track_a_rerankers import mean_gain_interval
from .compare_track_a_vote_fusion import fuse_candidate, fusion_inputs, paired_threshold, vote_scores
from .data import read_annotations, split_by_person
from .full_track_a_candidates import REFINER_FEATURES
from .refine_track_a_boxes import ious_for_boxes
from .rerank_track_a import person_fold_assignments, ranking_features
from .rerank_track_a_rectangles import ASPECT_RATIOS, anchors_from_corners, load_predictions, rectangle_features, rectangular_proposals
from .track_a_direct_rectangles import ChannelMap
from .train_track_a import image_path
from .train_track_a_full import SEED, SHARD_PHOTOS, feature_shards, fit_ranker, mine_ranker_negatives, save_json, saved_test_rows


HOG_GROUP_SIZE = 1 + len(ASPECT_RATIOS)
# Candidate metadata has margin, gap, rank, geometry and aspect ratio before the colour cues.
RANK_COLUMN = -9
RATIO_COLUMN = -4


def hog_slot(ranks, square, ratios):
    variant = np.where(square, 0, np.where(ratios < 1, 1, 2))
    return HOG_GROUP_SIZE * ranks.astype(np.intp) + variant


def merged_features(hog, direct):
    hog_source = np.zeros((len(hog), 1), dtype=hog.dtype)
    direct_source = np.ones((len(direct), 1), dtype=direct.dtype)
    return np.concatenate((np.column_stack((hog, hog_source)), np.column_stack((direct, direct_source))))


def merge_candidates(hog_dir, direct_dir, budget, start, rows):
    name = f"{start:06d}.npz"
    with np.load(hog_dir / name) as hog, np.load(direct_dir / name) as direct:
        direct_owners = direct["owners"]
        hog_owners = hog["owners"]
        if any(np.any((owners < start) | (owners >= start + len(rows))) for owners in (hog_owners, direct_owners)):
            raise ValueError("Candidate checkpoints use a different training photo order.")
        direct_counts = np.bincount(direct_owners - start, minlength=len(rows))
        if np.any(direct_counts > budget):
            raise ValueError("Direct proposals exceed the combined refinement budget.")
        raw_hog = hog["features"]
        keep = hog_slot(raw_hog[:, RANK_COLUMN], hog["square"], raw_hog[:, RATIO_COLUMN]) < (
            budget - direct_counts[hog_owners - start]
        )
        owners = np.r_[hog_owners[keep], direct_owners]
        order = np.argsort(owners, kind="stable")
        return {
            "features": merged_features(raw_hog[keep], direct["features"])[order],
            "final_crop": merged_features(hog["final_crop"][keep], direct["final_crop"])[order],
            "owners": owners[order],
            **{
                key: np.concatenate((hog[key][keep], direct[key]))[order]
                for key in ("ious", "targets", "weights", "square")
            },
        }


def hog_proposals(photo, detector, settings, slots):
    windows = shortlist(photo, detector, settings)
    if not windows or slots == 0:
        return np.empty((0, 4)), np.empty((0, REFINER_FEATURES), dtype=np.float32)
    square = ranking_features(windows, photo.size, settings["hog_grid"])
    boxes = np.asarray([window.box for window in windows]) / (*photo.size, *photo.size)
    rectangles, origins, ratios = rectangular_proposals(anchors_from_corners(boxes))
    square_ids = np.arange(len(windows))
    keep_square = HOG_GROUP_SIZE * square_ids < slots
    keep_rectangle = hog_slot(origins, np.zeros(len(origins), dtype=bool), ratios) < slots
    square_vectors = np.column_stack((square[keep_square], np.ones(keep_square.sum(), dtype=np.float32)))
    if np.any(keep_rectangle):
        rect_vectors = rectangle_features(
            photo.convert("L"), rectangles[keep_rectangle], square[origins[keep_rectangle]], ratios[keep_rectangle],
        )
    else:
        rect_vectors = np.empty((0, square_vectors.shape[1]), dtype=np.float32)
    return np.concatenate((boxes[keep_square], rectangles[keep_rectangle])), np.concatenate((square_vectors, rect_vectors))


def cached_direct(directory, start):
    with np.load(directory / f"{start:06d}.npz") as shard:
        splits = np.cumsum(shard["counts"])[:-1]
        return list(zip(np.split(shard["boxes"], splits), np.split(shard["margins"], splits), strict=True))


def combined_windows(photo, hog_detector, direct_detector, settings, direct_data=None, *, direct_channel_map=ChannelMap):
    limit = settings["shortlist_limit"]
    budget = HOG_GROUP_SIZE * limit
    direct, margins = (direct_shortlist(photo, direct_detector, settings, channel_map=direct_channel_map)
                       if direct_data is None else direct_data)
    hog, hog_vectors = hog_proposals(photo, hog_detector, settings, budget - len(direct))
    boxes = np.concatenate((hog, direct))
    if len(boxes) > budget:
        raise ValueError("Combined proposals exceeded the HOG refinement budget.")
    if not len(boxes):
        return None
    direct_vectors = rectangle_vectors(photo, direct, margins) if len(direct) else hog_vectors[:0]
    vectors = np.concatenate((hog_vectors, direct_vectors))
    seeds = vectors[:, -6].copy()
    seeds[len(hog):] += limit
    return boxes, vectors, seeds, len(hog)


def proposal_features(photo, hog_detector, direct_detector, settings, colour, refiner, direct_data=None, *,
                      direct_channel_map=ChannelMap):
    windows = combined_windows(photo, hog_detector, direct_detector, settings, direct_data,
                               direct_channel_map=direct_channel_map)
    if windows is None:
        return None
    boxes, vectors, seeds, count_hog = windows
    original, refined, appearances = refined_crops(photo, boxes, vectors, colour, refiner)
    raw = merged_features(original[:count_hog], original[count_hog:])
    crops = merged_features(appearances[:count_hog], appearances[count_hog:])
    return boxes, refined, raw, crops, vectors, seeds, count_hog


def score_batch(photos, detectors, settings, colour, refiners, classifier, scorer, vote_weight, fusion_setting,
                weights, fold_by_user, direct_cache, start, rows, *, graded_ranker=None, fixed_blend=None):
    coverage = np.zeros((len(rows), 2))
    scores = np.zeros((len(rows), len(weights)))
    choices = np.zeros((len(rows), len(weights), 4))
    source_choices = np.full(scores.shape, -1, dtype=np.int8)
    counts = np.zeros((len(rows), 2), dtype=np.int16)
    fixed_top = np.zeros((len(rows), 4)) if graded_ranker is not None else None
    cached = None if direct_cache is None else cached_direct(direct_cache, start)
    for i, row in enumerate(rows):
        if cached is None:
            hog_detector, direct_detector = detectors
            refiner = refiners
        else:
            fold = fold_by_user[row.user_id]
            hog_detector = detectors[fold]
            direct_detector = None
            refiner = refiners[fold]
        with Image.open(image_path(photos, row)) as photo:
            prepared = proposal_features(photo, hog_detector, direct_detector, settings, colour, refiner,
                                         None if cached is None else cached[i])
        if prepared is None:
            continue
        boxes, refined, raw, crops, vectors, seeds, count_hog = prepared
        counts[i] = (count_hog, len(boxes) - count_hog)
        truth = truth_corners(np.asarray(row.box))
        refined_iou = ious_for_boxes(refined, truth)
        coverage[i] = (ious_for_boxes(boxes, truth).max(), refined_iou.max())
        binary = classifier.predict_proba(raw)[:, 1]
        context = np.clip(scorer.predict(crops), 0, 1)
        candidates = np.column_stack((refined, vectors[:, -8], seeds, binary, context))
        if graded_ranker is None:
            rankings = (vote_scores(candidates, weight, vote_weight) for weight in weights)
        else:
            baseline_votes, baseline_voters = vote_scores(candidates, fixed_blend, vote_weight)
            ordered = refined_iou[np.argsort(-baseline_votes, kind="stable")]
            fixed_top[i] = [ordered[:k].max() for k in (1, 5, 20, len(ordered))]
            margins = graded_ranker.inplace_predict(crops)
            percentile = (rankdata(margins, method="average") - 1) / max(1, len(margins) - 1)
            rankings = ((baseline_votes + weight * percentile, baseline_voters) for weight in weights)
        for column, (votes, voters) in enumerate(rankings):
            winner = int(votes.argmax())
            final = fuse_candidate(refined, seeds, voters, winner, (fusion_setting,))[0]
            scores[i, column] = ious_for_boxes(final[None, :], truth)[0]
            choices[i, column] = final
            source_choices[i, column] = winner >= count_hog
    result = {"scores": scores, "coverage": coverage, "boxes": choices, "sources": source_choices, "counts": counts}
    if fixed_top is not None:
        result["fixed_top"] = fixed_top
    return result


def inputs(data_dir, art):
    old = art / "track_a_boosted_rerank_full_30000"
    hog = art / "track_a_boosted_rerank_full"
    direct = art / "track_a_direct_rectangles"
    _, tuning, test = fusion_inputs(data_dir, old)
    annotation = data_dir / "train.csv"
    train, _ = split_by_person(list(read_annotations(annotation)), test_size=0.2, seed=SEED)
    permutation = Random(SEED).sample(train, len(train))
    fold_by_user = {
        row.user_id: int(fold) for row, fold in zip(permutation, person_fold_assignments(permutation, SEED), strict=True)
    }
    training = Random(SEED).sample(train, TRAIN_PHOTOS)
    if set(row.user_id for row in tuning) & set(row.user_id for row in training):
        raise ValueError("The reranker training and tuning users must be disjoint.")
    if any(json.loads((path / "run.json").read_text())["training_photos"] != TRAIN_PHOTOS for path in (hog, direct)):
        raise ValueError("The two candidate banks use a different training sample size.")
    return old, hog, direct, training, tuning, test, fold_by_user


def write_report(root, saved, previous, files, tuning_report):
    identities = [(row["image_id"], row["user_id"]) for row in saved]
    if identities != [(row["image_id"], row["user_id"]) for row in previous]:
        raise ValueError("The combined run differs from the saved test manifest.")
    baseline = np.asarray([float(row["fusion_iou"]) for row in previous])
    selected = read_arrays(files, "scores")[:, 0]
    boxes = read_arrays(files, "boxes")[:, 0]
    sources = read_arrays(files, "sources")[:, 0]
    cover = read_arrays(files, "coverage")
    counts = read_arrays(files, "counts")
    metrics = tuning_report | {
        "test_photos": len(saved), "reference_mean_iou": float(baseline.mean()), "combined_mean_iou": float(selected.mean()),
        "test_best_raw_mean_iou": float(cover[:, 0].mean()), "test_best_refined_mean_iou": float(cover[:, 1].mean()),
        "maximum_test_proposals": int(counts.sum(axis=1).max()),
        "test_direct_winners": int((sources == 1).sum()),
        "mean_iou_gain_ci_95_by_user": mean_gain_interval(selected - baseline, [user for _, user in identities], SEED),
        "iou_at_least_0_5": paired_threshold(baseline, selected, 0.5, label="combined"),
        "iou_at_least_0_75": paired_threshold(baseline, selected, 0.75, label="combined"),
    }
    temporary = root / "predictions.csv.tmp"
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("image_id", "user_id", "fusion_iou", "combined_iou", "best_refined_iou",
                         "direct_winner", "hog_proposals", "direct_proposals", "left", "top", "right", "bottom"))
        writer.writerows(
            (*identity, *ious, source, *count, *box)
            for identity, ious, source, count, box in zip(
                identities, np.column_stack((baseline, selected, cover[:, 1])), sources, counts, boxes, strict=True,
            )
        )
    temporary.replace(root / "predictions.csv")
    save_json(root / "metrics.json", metrics)
    print(json.dumps(metrics, indent=2), flush=True)


def run(args):
    root, art = args.output_dir, args.artifacts
    old, hog, direct, training, tuning, test, fold_by_user = inputs(args.data_dir, art)
    fusion = old / "vote_fusion"
    reference = json.loads((fusion / "metrics.json").read_text())
    fusion_setting = reference["minimum_neighbor_iou"], reference["movement_fraction"]
    vote_weight = reference["geometric_vote_weight"]
    full = art / "track_a_full"
    first, second, third, final_edges = refinement_paths(art)
    hog_models = [hog / "boosted_detector.ubj", *(hog / f"boosted_fold_{i + 1}.ubj" for i in range(3))]
    direct_final = direct / "detector_0.ubj"
    model_path = full / "model.joblib"
    source_files = [
        args.data_dir / "train.csv", hog / "run.json", direct / "run.json", *hog_models, direct_final,
        model_path, fusion / "metrics.json", fusion / "predictions.csv", *first,
        *(path / f"{edge}.joblib" for path in (*second, *third, *final_edges) for edge in EDGES),
    ]
    model = joblib.load(model_path)
    settings, colour = model["settings"], model["colour"]
    limit = settings["shortlist_limit"]
    budget = HOG_GROUP_SIZE * limit
    metadata = {
        "schema": 1, "budget": budget, "direct_limit": limit, "training_photos": len(training),
        "source_sha256": [digest(path) for path in source_files], "weight_grid": list(WEIGHTS),
    }
    config = root / "run.json"
    if config.exists() and json.loads(config.read_text()) != metadata:
        raise ValueError("The saved combined candidate caches use a different experiment.")
    save_json(config, metadata)
    folds = np.asarray([fold_by_user[row.user_id] for row in training])
    files = feature_shards(root, "candidates", training, args.workers, partial(
        merge_candidates, hog / "candidates", direct / "candidates", budget,
    ))
    fold_rankers = tuple(fit_ranker(root, f"ranker_fold_{i + 1}", files, folds, i) for i in range(3))
    negatives = mine_ranker_negatives(root, files, folds, fold_rankers, args.workers)
    ranker = fit_ranker(root, "ranker", files, folds, mined=negatives)
    targets, weights = (read_arrays(files, key) for key in ("targets", "weights"))
    with threadpool_limits(limits=args.workers, user_api="openmp"):
        scorer = fit_scorer(root, "final_crop", files, targets, weights)

    photos = args.data_dir / "photos/train"
    fold_refiners = tuple((joblib.load(path), (load_edges(second[i]), load_edges(third[i]))) for i, path in enumerate(first))
    if args.foreground_map:
        train, _ = split_by_person(list(read_annotations(args.data_dir / "train.csv")), test_size=0.2, seed=SEED)
        excluded = {row.user_id for row in (*training, *tuning)}
        eligible = [row for row in train if row.user_id not in excluded]
        foreground_training = Random(SEED + 1).sample(eligible, min(args.foreground_training_photos, len(eligible)))
        foreground_trial(
            root, foreground_training, tuning, test, full / "predictions.csv", fold_by_user, direct / "coverage", args.workers,
            proposal_features, cached_direct, photos, settings, colour, ranker, scorer, vote_weight, fusion_setting,
            tuple(map(load_detector, hog_models[1:])), fold_refiners,
            (load_detector(hog_models[0]), load_detector(direct_final)),
            (model["refiners"], tuple(load_edges(path) for path in final_edges)),
        )
        return
    if args.challenger or args.last_refiner:
        saved = saved_test_rows(test, full / "predictions.csv")
        by_id = {row.image_id: row for row in test}
        rows = [by_id[row["image_id"]] for row in saved]
        train, _ = split_by_person(list(read_annotations(args.data_dir / "train.csv")), test_size=0.2, seed=SEED)
        excluded = {row.user_id for row in (*training, *tuning)}
        eligible = [row for row in train if row.user_id not in excluded]
        requested = args.challenger_training_photos if args.challenger else args.refiner_training_photos
        extra_training = Random(SEED + 1).sample(eligible, min(requested, len(eligible)))
        direct_models = [direct / f"detector_{index}.ubj" for index in range(1, 4)]
        fold_detectors = tuple((load_detector(left), load_detector(right))
                               for left, right in zip(hog_models[1:], direct_models, strict=True))
        final_detectors = load_detector(hog_models[0]), load_detector(direct_final)
        final_refiner = model["refiners"], tuple(load_edges(path) for path in final_edges)
        if args.challenger:
            challenger_trial(
                root, extra_training, tuning, rows, saved, fold_by_user, direct / "coverage", args.workers,
                proposal_features, cached_direct, photos, settings, colour, ranker, scorer, vote_weight, fusion_setting,
                fold_detectors, fold_refiners, final_detectors, final_refiner, direct_models,
            )
        else:
            last_refiner_trial(
                root, extra_training, tuning, rows, saved, fold_by_user, direct / "coverage", args.workers,
                combined_windows, cached_direct, merged_features, photos, settings, colour, ranker, scorer,
                vote_weight, fusion_setting, fold_detectors, fold_refiners, final_detectors, final_refiner, direct_models,
            )
        return
    if args.graded_ranker:
        saved = saved_test_rows(test, full / "predictions.csv")
        by_id = {row.image_id: row for row in test}
        rows = [by_id[row["image_id"]] for row in saved]
        tune_batch = partial(
            score_batch, photos, tuple(map(load_detector, hog_models[1:])), settings, colour, fold_refiners,
            ranker, scorer, vote_weight, fusion_setting,
        )
        test_batch = partial(
            score_batch, photos, (load_detector(hog_models[0]), load_detector(direct_final)), settings, colour,
            (model["refiners"], tuple(load_edges(path) for path in final_edges)), ranker, scorer, vote_weight, fusion_setting,
        )
        graded_trial(root, files, training, tuning, rows, saved, tune_batch, test_batch, fold_by_user,
                     direct / "coverage", args.workers)
        return
    tune = feature_shards(root, "tuning", tuning, args.workers, partial(
        score_batch, photos, tuple(map(load_detector, hog_models[1:])), settings, colour, fold_refiners,
        ranker, scorer, vote_weight, fusion_setting, WEIGHTS, fold_by_user, direct / "coverage",
    ))
    values = read_arrays(tune, "scores")
    means = values.mean(axis=0)
    selected = int(means.argmax())
    weight = WEIGHTS[selected]
    coverage = read_arrays(tune, "coverage")
    tune_counts = read_arrays(tune, "counts")
    tuning_report = {
        "training_photos": len(training), "training_candidates": len(targets), "refinement_budget": budget,
        "tuning_photos": len(tuning), "tuning_best_raw_mean_iou": float(coverage[:, 0].mean()),
        "tuning_best_refined_mean_iou": float(coverage[:, 1].mean()),
        "maximum_tuning_proposals": int(tune_counts.sum(axis=1).max()),
        "tuning_mean_iou": dict(zip(map(str, WEIGHTS), means.tolist(), strict=True)),
        "selected_blend_weight": weight,
    }
    save_json(root / "tuning_metrics.json", tuning_report)
    print(f"Selected blend weight {weight:g} on tuning; mean IoU {means[selected]:.4f}, "
          f"best available refined mean IoU {coverage[:, 1].mean():.4f}.", flush=True)

    saved = saved_test_rows(test, full / "predictions.csv")
    by_id = {row.image_id: row for row in test}
    rows = [by_id[row["image_id"]] for row in saved]
    refiner = model["refiners"], tuple(load_edges(path) for path in final_edges)
    test_files = feature_shards(root, "test", rows, args.workers, partial(
        score_batch, photos, (load_detector(hog_models[0]), load_detector(direct_final)), settings, colour, refiner,
        ranker, scorer, vote_weight, fusion_setting, (weight,), fold_by_user, None,
    ))
    write_report(root, saved, load_predictions(fusion / "predictions.csv"), test_files, tuning_report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("dataset/track_a_data"))
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--workers", type=int, default=6)
    comparison = parser.add_mutually_exclusive_group()
    comparison.add_argument("--graded-ranker", action="store_true", help="Compare a photo-grouped graded ranker with the completed combined model.")
    comparison.add_argument("--challenger", action="store_true", help="Compare a learned switch with the completed combined model.")
    comparison.add_argument("--last-refiner", action="store_true", help="Refit the last box correction and keep combined winners fixed.")
    comparison.add_argument("--foreground-map", action="store_true", help="Tune a learned foreground vote without changing the proposal pool.")
    parser.add_argument("--challenger-training-photos", type=int, default=3000)
    parser.add_argument("--refiner-training-photos", type=int, default=3000)
    parser.add_argument("--foreground-training-photos", type=int, default=3000)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.output_dir is None:
        args.output_dir = args.artifacts / "track_a_combined_proposals"
    if (args.graded_ranker or args.challenger or args.last_refiner or args.foreground_map) and not (args.output_dir / "metrics.json").is_file():
        parser.error("Complete the combined proposal run before comparing a new ranking rule.")
    if args.challenger_training_photos < 1:
        parser.error("--challenger-training-photos must be positive")
    if args.refiner_training_photos < 1:
        parser.error("--refiner-training-photos must be positive")
    if args.foreground_training_photos < 1:
        parser.error("--foreground-training-photos must be positive")
    args.output_dir.mkdir(exist_ok=True)
    with (args.output_dir / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args)


if __name__ == "__main__":
    main()
