"""Rescore the top five distinct detector windows after box fusion."""

import csv
import json
from functools import partial

import numpy as np
from PIL import Image

from .compare_track_a_context_detector_rerank import shortlist
from .compare_track_a_edge_refinement import digest, truth_corners
from .compare_track_a_final_crop_blend import add_context
from .compare_track_a_refined_crops import crop_features, read_arrays
from .compare_track_a_rerankers import mean_gain_interval
from .compare_track_a_vote_fusion import fuse_candidate, paired_threshold, vote_scores
from .refine_track_a_boxes import ious_for_boxes
from .rerank_track_a import ranking_features
from .rerank_track_a_rectangles import (
    anchors_from_corners, load_predictions, rectangle_features, rectangular_proposals,
)
from .track_a_selection_trials import distinct_seed_voters, read_cached_photos
from .train_track_a import image_path
from .train_track_a_full import SEED, SHARD_PHOTOS, feature_shards, save_json


UPDATE_WEIGHTS = (0.0, 0.125, 0.25, 0.5, 1.0, 2.0)
COORDINATES = ("left", "top", "right", "bottom")


def top_fused(candidates, fixed_weight, vote_weight, fusion_setting):
    votes, neighbors = vote_scores(candidates, fixed_weight, vote_weight)
    boxes = candidates[:, :4]
    seeds = candidates[:, 5]
    finalists = distinct_seed_voters(seeds, np.argsort(-votes, kind="stable"))
    fused = np.asarray([
        fuse_candidate(boxes, seeds, neighbors, index, (fusion_setting,))[0] for index in finalists
    ])
    return finalists, fused, votes[finalists]


def finalist_metadata(photo, detector, settings, cached, finalists):
    windows = shortlist(photo, detector, settings)
    squares = ranking_features(windows, photo.size, settings["hog_grid"])
    boxes = np.asarray([window.box for window in windows]) / (*photo.size, *photo.size)
    rectangles, origins, ratios = rectangular_proposals(anchors_from_corners(boxes))
    seeds = np.r_[np.arange(len(squares)), origins]
    np.testing.assert_array_equal(cached[:, 5], seeds)
    np.testing.assert_array_equal(cached[:, 4], squares[seeds, -7])

    metadata = np.ones((len(finalists), 8), dtype=np.float32)
    is_square = finalists < len(squares)
    metadata[is_square, :7] = squares[finalists[is_square], -7:]
    rectangle_ids = finalists[~is_square] - len(squares)
    if len(rectangle_ids):
        vectors = rectangle_features(
            photo.convert("L"), rectangles[rectangle_ids], squares[origins[rectangle_ids]], ratios[rectangle_ids],
        )
        metadata[~is_square] = vectors[:, -8:]
    return metadata


def fresh_crop_scores(photo, candidates, finalists, fused, detector, settings, colour, scorer):
    metadata = finalist_metadata(photo, detector, settings, candidates, finalists)
    boxes = np.concatenate((candidates[finalists, :4], fused))
    vectors = np.concatenate((metadata, metadata))
    appearance, = crop_features(photo, (boxes,), vectors, colour)
    appearance = add_context(photo, boxes, appearance, vectors, colour)
    original, updated = np.split(np.clip(scorer.predict(appearance), 0, 1), 2)
    np.testing.assert_allclose(original, candidates[finalists, 7], atol=1e-12, rtol=1e-10)
    return original, updated


def score_batch(cache, score_args, fixed_weight, vote_weight, fusion_setting, start, rows):
    photos, detector, settings, colour, _, _, scorer = score_args
    path = cache / f"{start:06d}.npz"
    overlaps, choices, coordinates = [], [], []
    for candidates, row in zip(read_cached_photos([path]), rows, strict=True):
        finalists, fused, votes = top_fused(candidates, fixed_weight, vote_weight, fusion_setting)
        iou = ious_for_boxes(fused, truth_corners(np.asarray(row.box)))
        if len(finalists) > 1:
            selected_detector = detector[row.user_id] if isinstance(detector, dict) else detector
            with Image.open(image_path(photos, row)) as photo:
                original, updated = fresh_crop_scores(
                    photo, candidates, finalists, fused, selected_detector, settings, colour, scorer,
                )
            adjustment = fixed_weight * (updated - original)
            selected = (votes[:, None] + adjustment[:, None] * UPDATE_WEIGHTS).argmax(axis=0)
        else:
            selected = np.zeros(len(UPDATE_WEIGHTS), dtype=np.intp)
        overlaps.append(np.r_[iou[selected], iou.max()])
        choices.append(selected)
        coordinates.append(fused[selected])
    return {"scores": np.asarray(overlaps), "choices": np.asarray(choices), "boxes": np.asarray(coordinates)}


def tuning_opportunity(cache, rows, fixed_weight, vote_weight, fusion_setting):
    paths = [cache / f"{start:06d}.npz" for start in range(0, len(rows), SHARD_PHOTOS)]
    overlaps = []
    for candidates, row in zip(read_cached_photos(paths), rows, strict=True):
        _, fused, _ = top_fused(candidates, fixed_weight, vote_weight, fusion_setting)
        values = ious_for_boxes(fused, truth_corners(np.asarray(row.box)))
        overlaps.append((values[0], values.max()))
    return np.asarray(overlaps)


def fused_shortlist_trial(root, saved, rows, tuning, test_args, tune_args, workers):
    cache = root / "selection_trials"
    fusion = root / "vote_fusion"
    fusion_metrics = json.loads((fusion / "metrics.json").read_text())
    fixed_weight = fusion_metrics["fixed_blend_weight"]
    vote_weight = fusion_metrics["geometric_vote_weight"]
    fusion_setting = fusion_metrics["minimum_neighbor_iou"], fusion_metrics["movement_fraction"]
    output = root / "fused_shortlist"
    output.mkdir(exist_ok=True)
    config = {
        "update_weights": list(UPDATE_WEIGHTS),
        "source_sha256": {
            str(path.relative_to(root)): digest(path)
            for path in (root / "run.json", root / "final_crop.joblib", cache / "run.json", fusion / "metrics.json")
        },
    }
    config_path = output / "run.json"
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise ValueError("The fused shortlist cache belongs to a different fusion or crop scorer.")
    save_json(config_path, config)

    opportunity = tuning_opportunity(cache / "tuning", tuning, fixed_weight, vote_weight, fusion_setting)
    baseline, oracle = opportunity.T
    fusion_mean = next(
        item["mean_iou"] for item in fusion_metrics["tuning_mean_iou"]
        if (item["minimum_neighbor_iou"], item["movement_fraction"]) == fusion_setting
    )
    np.testing.assert_allclose(baseline.mean(), fusion_mean, atol=1e-12, rtol=1e-10)
    tuning_metrics = {
        "tuning_photos": len(tuning),
        "reference_tuning_mean_iou": float(baseline.mean()),
        "best_fused_tuning_mean_iou": float(oracle.mean()),
        "photos_with_a_better_fused_alternative": int((oracle > baseline).sum()),
        "tuning_opportunity_iou_at_least_0_5": paired_threshold(baseline, oracle, 0.5, label="oracle"),
        "tuning_opportunity_iou_at_least_0_75": paired_threshold(baseline, oracle, 0.75, label="oracle"),
    }
    print(f"Tuning mean IoU: fused winner {baseline.mean():.4f}, best of five {oracle.mean():.4f}.", flush=True)
    save_json(output / "tuning_metrics.json", tuning_metrics)
    if not np.any(oracle > baseline):
        print("The tuning photos had no better fused alternatives.", flush=True)
        return

    tuning_files = feature_shards(output, "tuning", tuning, workers, partial(
        score_batch, cache / "tuning", tune_args, fixed_weight, vote_weight, fusion_setting,
    ))
    tuning_scores = read_arrays(tuning_files, "scores")
    np.testing.assert_allclose(tuning_scores[:, [0, -1]], opportunity, atol=1e-12, rtol=1e-10)
    means = tuning_scores[:, :-1].mean(axis=0)
    best = int(means.argmax())
    # If zero wins, test the best nonzero setting as a diagnostic of the available headroom.
    challenger = best or 1 + int(means[1:].argmax())
    tuning_metrics |= {
        "selected_update_weight": UPDATE_WEIGHTS[best],
        "compared_update_weight": UPDATE_WEIGHTS[challenger],
        "tuning_mean_iou_by_update_weight": dict(zip(map(str, UPDATE_WEIGHTS), means.tolist(), strict=True)),
    }
    save_json(output / "tuning_metrics.json", tuning_metrics)
    print(f"Selected update weight {UPDATE_WEIGHTS[best]:g} on tuning. "
          f"Comparing weight {UPDATE_WEIGHTS[challenger]:g} on the fixed test photos.", flush=True)

    previous = load_predictions(fusion / "predictions.csv")
    identity = [(row["image_id"], row["user_id"]) for row in saved]
    if identity != [(row["image_id"], row["user_id"]) for row in previous]:
        raise ValueError("The fusion predictions use a different test manifest.")
    files = feature_shards(output, "test", rows, workers, partial(
        score_batch, cache / "test", test_args, fixed_weight, vote_weight, fusion_setting,
    ))
    scores = read_arrays(files, "scores")
    boxes = read_arrays(files, "boxes")
    choices = read_arrays(files, "choices")
    baseline, candidate, best_available = scores[:, [0, challenger, -1]].T
    np.testing.assert_allclose(baseline, [float(row["fusion_iou"]) for row in previous], atol=1e-12, rtol=1e-10)
    np.testing.assert_allclose(boxes[:, 0], [[float(row[f"fused_{side}"]) for side in COORDINATES] for row in previous],
                               atol=1e-12, rtol=1e-10)
    metrics = tuning_metrics | {
        "test_photos": len(rows),
        "reference_test_mean_iou": float(baseline.mean()),
        "rescored_test_mean_iou": float(candidate.mean()),
        "best_fused_test_mean_iou": float(best_available.mean()),
        "different_winners": int((choices[:, challenger] != 0).sum()),
        "mean_iou_gain_ci_95_by_user": mean_gain_interval(candidate - baseline, [user for _, user in identity], SEED),
        "test_iou_at_least_0_5": paired_threshold(baseline, candidate, 0.5, label="rescored"),
        "test_iou_at_least_0_75": paired_threshold(baseline, candidate, 0.75, label="rescored"),
    }
    temporary = output / "predictions.csv.tmp"
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("image_id", "user_id", "fusion_iou", "rescored_iou", "best_fused_iou", "chosen_rank",
                         *(f"rescored_{side}" for side in COORDINATES)))
        writer.writerows(
            (*pair, *ious, rank + 1, *coords)
            for pair, ious, rank, coords in zip(identity, scores[:, [0, challenger, -1]],
                                                 choices[:, challenger], boxes[:, challenger], strict=True)
        )
    temporary.replace(output / "predictions.csv")
    save_json(output / "metrics.json", metrics)
    print(json.dumps(metrics, indent=2), flush=True)
