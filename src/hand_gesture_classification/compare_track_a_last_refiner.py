"""Refit the final correction of combined Track A proposals with their winners fixed."""

import csv
import hashlib
import json
from functools import partial

import joblib
import numpy as np
from PIL import Image
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from .color_contours import candidate_colour_cues
from .compare_track_a_direct_rectangles import before_last_refiner
from .compare_track_a_edge_refinement import digest, truth_corners
from .compare_track_a_final_crop_blend import WEIGHTS, add_context, advance
from .compare_track_a_refined_crops import read_arrays
from .compare_track_a_rerankers import mean_gain_interval
from .compare_track_a_vote_fusion import fuse_candidate, paired_threshold, vote_scores
from .full_track_a_candidates import RANK_FEATURES
from .refine_track_a_boxes import TRAIN_MIN_IOU, correction_targets, ious_for_boxes, refine_boxes
from .rerank_track_a_rectangles import anchors_from_corners, load_predictions
from .train_track_a import image_path
from .train_track_a_full import SEED, feature_shards, save_json, save_model


STRENGTHS = (0.0, 0.25, 0.5, 0.75, 1.0)
SHIFT_LIMIT = 0.25
SIZE_LIMIT = 1.5
COORDINATES = ("left", "top", "right", "bottom")
FEATURE_WIDTH = RANK_FEATURES + 6


def refiner_features(boxes, appearance, image_size, count_hog):
    anchors = anchors_from_corners(boxes)
    width, height = (anchors[:, 2:] * image_size).T
    ratios = np.divide(width, height, out=np.zeros_like(width), where=height > 0)
    direct = np.arange(len(boxes)) >= count_hog
    return np.column_stack((appearance, anchors, ratios, direct)).astype(np.float32)


def training_batch(propose, photos, settings, colour, detectors, refiners, fold_by_user, _start, rows):
    features, targets, weights = [], [], []
    for row in rows:
        fold = fold_by_user[row.user_id]
        with Image.open(image_path(photos, row)) as photo:
            prepared = propose(photo, *detectors[fold], settings)
            if prepared is None:
                continue
            raw, vectors, _, count_hog = prepared
            intermediate, appearance = before_last_refiner(photo, raw, vectors, colour, refiners[fold])
            truth = truth_corners(np.asarray(row.box))
            keep = ious_for_boxes(intermediate, truth) >= TRAIN_MIN_IOU
            if not np.any(keep):
                continue
            anchors = anchors_from_corners(intermediate[keep])
            target = correction_targets(anchors, np.broadcast_to(row.box, (len(anchors), 4)))
            features.append(refiner_features(intermediate, appearance, photo.size, count_hog)[keep])
            targets.append(np.clip(target, (-SHIFT_LIMIT,) * 2 + (-np.log(SIZE_LIMIT),) * 2,
                                   (SHIFT_LIMIT,) * 2 + (np.log(SIZE_LIMIT),) * 2))
            weights.append(np.full(len(anchors), 100.0 / len(anchors)))
    return {
        "features": np.concatenate(features) if features else np.empty((0, FEATURE_WIDTH), dtype=np.float32),
        "targets": np.concatenate(targets) if targets else np.empty((0, 4)),
        "weights": np.concatenate(weights) if weights else np.empty(0),
        "eligible_photos": np.array([len(weights)]),
    }


def fit_replacement(output, files, workers):
    path = output / "final_refiner.joblib"
    if path.is_file():
        return joblib.load(path)
    features, targets, weights = (read_arrays(files, key) for key in ("features", "targets", "weights"))
    if not len(features):
        raise ValueError("The held-out training proposals contained no suitable boxes.")
    models = []
    with threadpool_limits(limits=workers, user_api="openmp"):
        for axis, target in zip(("center x", "center y", "log width", "log height"), targets.T, strict=True):
            print(f"Fitting {axis} correction on {len(targets):,} proposals.", flush=True)
            model = HistGradientBoostingRegressor(
                max_iter=100, max_leaf_nodes=15, min_samples_leaf=40, early_stopping=False, random_state=SEED,
            )
            models.append(model.fit(features, target, sample_weight=weights))
    save_model(path, tuple(models))
    return tuple(models)


def evaluate_batch(propose, read_direct, merge_features, photos, settings, colour, classifier, scorer,
                   fixed_weight, vote_weight, fusion_setting, replacement, detectors, refiners, folds,
                   direct_cache, strengths, start, rows):
    direct = None if direct_cache is None else read_direct(direct_cache, start)
    scores = np.zeros((len(rows), len(strengths), 2))
    picked = np.zeros((len(rows), len(strengths), 4))
    counts = np.zeros((len(rows), 2), dtype=np.int16)
    winners = np.full(len(rows), -1, dtype=np.int16)
    for i, row in enumerate(rows):
        if folds is None:
            hog, rectangles = detectors
            refiner = refiners
        else:
            fold = folds[row.user_id]
            hog, rectangles = detectors[fold]
            refiner = refiners[fold]
        with Image.open(image_path(photos, row)) as photo:
            prepared = propose(photo, hog, rectangles, settings, None if direct is None else direct[i])
            if prepared is None:
                continue
            raw, vectors, seeds, count_hog = prepared
            intermediate, appearance = before_last_refiner(photo, raw, vectors, colour, refiner)
            old, old_crop = advance(photo, intermediate, appearance, vectors, colour, refiner[1][-1:])
            old_context = add_context(photo, old, old_crop, vectors, colour)
            original = np.column_stack((vectors, candidate_colour_cues(photo, raw, colour)))
            binary = classifier.predict_proba(merge_features(original[:count_hog], original[count_hog:]))[:, 1]
            context = np.clip(scorer.predict(merge_features(old_context[:count_hog], old_context[count_hog:])), 0, 1)
            features = refiner_features(intermediate, appearance, photo.size, count_hog)
            new = refine_boxes(intermediate, features, replacement, max_shift=SHIFT_LIMIT, max_size_ratio=SIZE_LIMIT)
        counts[i] = (count_hog, len(raw) - count_hog)
        candidates = np.column_stack((old, vectors[:, -8], seeds, binary, context))
        votes, voters = vote_scores(candidates, fixed_weight, vote_weight)
        winner = int(votes.argmax())
        winners[i] = winner
        truth = truth_corners(np.asarray(row.box))
        for column, weight in enumerate(strengths):
            refined = old if weight == 0 else old + weight * (new - old)
            fused = fuse_candidate(refined, seeds, voters, winner, (fusion_setting,), reference_boxes=old)[0]
            picked[i, column] = fused
            scores[i, column, 0] = ious_for_boxes(fused[None, :], truth)[0]
            scores[i, column, 1] = ious_for_boxes(refined, truth).max()
    return {"scores": scores, "boxes": picked, "counts": counts, "winners": winners}


def write_test(output, saved, previous, files, tuning):
    identity = [(row["image_id"], row["user_id"]) for row in saved]
    if identity != [(row["image_id"], row["user_id"]) for row in previous]:
        raise ValueError("The saved combined pipeline uses a different test manifest.")
    scores = read_arrays(files, "scores")
    boxes = read_arrays(files, "boxes")
    counts = read_arrays(files, "counts")
    winners = read_arrays(files, "winners")
    baseline, changed = scores[:, :, 0].T
    old_best, new_best = scores[:, :, 1].T
    np.testing.assert_allclose(baseline, [float(row["combined_iou"]) for row in previous], atol=1e-12, rtol=1e-10)
    np.testing.assert_allclose(old_best, [float(row["best_refined_iou"]) for row in previous], atol=1e-12, rtol=1e-10)
    np.testing.assert_allclose(boxes[:, 0], [[float(row[key]) for key in COORDINATES] for row in previous],
                               atol=1e-12, rtol=1e-10)
    np.testing.assert_array_equal(counts, [[int(row[k]) for k in ("hog_proposals", "direct_proposals")] for row in previous])
    users = [user for _, user in identity]
    metrics = tuning | {
        "test_photos": len(saved), "reference_mean_iou": float(baseline.mean()), "refitted_mean_iou": float(changed.mean()),
        "reference_best_available_mean_iou": float(old_best.mean()), "refitted_best_available_mean_iou": float(new_best.mean()),
        "test_boxes_changed": int(np.any(boxes[:, 0] != boxes[:, 1], axis=1).sum()),
        "mean_iou_gain_ci_95_by_user": mean_gain_interval(changed - baseline, users, SEED),
        "best_available_gain_ci_95_by_user": mean_gain_interval(new_best - old_best, users, SEED),
        "iou_at_least_0_5": paired_threshold(baseline, changed, 0.5, label="refitted"),
        "iou_at_least_0_75": paired_threshold(baseline, changed, 0.75, label="refitted"),
    }
    temporary = output / "predictions.csv.tmp"
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("image_id", "user_id", "combined_iou", "refitted_iou", "combined_best_available_iou",
                         "refitted_best_available_iou", "winning_proposal_index", *COORDINATES))
        writer.writerows(
            (*pair, *iou, int(winner), *coordinates)
            for pair, iou, winner, coordinates in zip(
                identity, np.column_stack((baseline, changed, old_best, new_best)), winners, boxes[:, 1], strict=True,
            )
        )
    temporary.replace(output / "predictions.csv")
    save_json(output / "metrics.json", metrics)
    print(json.dumps(metrics, indent=2), flush=True)


def last_refiner_trial(root, training, tuning, test, saved, fold_by_user, direct_cache, workers,
                       propose, read_direct, merge_features, photos, settings, colour, classifier, scorer,
                       vote_weight, fusion_setting, fold_detectors, fold_refiners, final_detectors, final_refiner,
                       direct_models):
    output = root / "last_refiner"
    output.mkdir(exist_ok=True)
    fixed_weight = json.loads((root / "metrics.json").read_text())["selected_blend_weight"]
    config = {
        "schema": 1, "target_box_format": "xywh", "training_photos": len(training), "strengths": list(STRENGTHS),
        "training_ids_sha256": hashlib.sha256("\n".join(row.image_id for row in training).encode()).hexdigest(),
        "source_sha256": [digest(path) for path in (
            root / "run.json", root / "metrics.json", root / "predictions.csv",
            root / "ranker.joblib", root / "final_crop.joblib", *direct_models,
        )],
    }
    configuration = output / "run.json"
    if configuration.exists() and json.loads(configuration.read_text()) != config:
        raise ValueError("The last-refiner checkpoints use a different training split or pipeline.")
    save_json(configuration, config)
    print(f"Extracting two-pass boxes from {len(training):,} training photos of held-out people.", flush=True)
    train = feature_shards(output, "training_xywh", training, workers, partial(
        training_batch, propose, photos, settings, colour, fold_detectors, fold_refiners, fold_by_user,
    ))
    model = fit_replacement(output, train, workers)
    shared = partial(
        evaluate_batch, propose, read_direct, merge_features, photos, settings, colour, classifier, scorer,
        fixed_weight, vote_weight, fusion_setting, model,
    )
    tune = feature_shards(output, "tuning", tuning, workers, partial(
        shared, fold_detectors, fold_refiners, fold_by_user, direct_cache, STRENGTHS,
    ))
    scores = read_arrays(tune, "scores")
    prior_files = sorted((root / "tuning").glob("*.npz"))
    expected = read_arrays(prior_files, "scores")[:, WEIGHTS.index(fixed_weight)]
    oracle = read_arrays(prior_files, "coverage")[:, 1]
    np.testing.assert_allclose(scores[:, 0], np.column_stack((expected, oracle)), atol=1e-12, rtol=1e-10)
    means = scores.mean(axis=0)
    choice = int(means[:, 0].argmax())
    compared = choice or 1 + int(means[1:, 0].argmax())
    tuning_metrics = {
        "training_photos": len(training), "training_users": len({row.user_id for row in training}),
        "photos_with_eligible_refinement_targets": int(read_arrays(train, "eligible_photos").sum()),
        "training_proposals": len(read_arrays(train, "targets")), "tuning_photos": len(tuning),
        "selected_strength": STRENGTHS[choice], "compared_strength": STRENGTHS[compared],
        "tuning_by_strength": {
            str(weight): {"winning_mean_iou": float(winner), "best_available_mean_iou": float(best)}
            for weight, (winner, best) in zip(STRENGTHS, means, strict=True)
        },
    }
    save_json(output / "tuning_metrics.json", tuning_metrics)
    print(json.dumps(tuning_metrics, indent=2), flush=True)
    test_files = feature_shards(output, "test", test, workers, partial(
        shared, final_detectors, final_refiner, None, None, (0.0, STRENGTHS[compared]),
    ))
    write_test(output, saved, load_predictions(root / "predictions.csv"), test_files, tuning_metrics)
