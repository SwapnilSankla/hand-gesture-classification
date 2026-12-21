"""Fit and compare the full-data shared reranker and foreground model."""

import csv
import json
from functools import partial

import joblib
import numpy as np
from PIL import Image
from threadpoolctl import threadpool_limits

from .compare_track_a_boosted_rerank import load_detector
from .compare_track_a_combined_proposals import proposal_features
from .compare_track_a_direct_rectangles import refinement_paths
from .compare_track_a_edge_refinement import truth_corners
from .compare_track_a_final_crop_blend import load_edges
from .compare_track_a_foreground import fit_map
from .compare_track_a_full_combined import foreground_patches
from .compare_track_a_refined_crops import fit_scorer, read_arrays
from .compare_track_a_rerankers import mean_gain_interval
from .compare_track_a_vote_fusion import fuse_candidate, paired_threshold, vote_scores
from .refine_track_a_boxes import ious_for_boxes
from .rerank_track_a_rectangles import load_predictions
from .track_a_direct_rectangles import ChannelMap
from .track_a_foreground_map import proposal_foreground
from .track_a_full_combined_candidates import read_candidate_counts, training_batch
from .train_track_a import image_path
from .train_track_a_full import SEED, feature_shards, fit_ranker, mine_ranker_negatives, save_json, saved_test_rows


CROP_WEIGHTS = (0.5, 1.0, 2.0, 4.0)
FOREGROUND_WEIGHTS = (0.0, 0.125, 0.25, 0.5, 1.0)
WEIGHT_GRID = tuple((crop, fg) for crop in CROP_WEIGHTS for fg in FOREGROUND_WEIGHTS)
COORDINATES = ("left", "top", "right", "bottom")


def fit_scores(root, files, mined, folds, workers):
    root.mkdir(exist_ok=True)
    classifier = fit_ranker(root, "ranker", files, folds, mined=mined)
    targets, weights = (read_arrays(files, key) for key in ("targets", "weights"))
    with threadpool_limits(limits=workers, user_api="openmp"):
        scorer = fit_scorer(root, "final_crop", files, targets, weights)
    return classifier, scorer


def score_batch(photos, settings, colour, classifiers, vote_weight, fusion_setting,
                detectors, refiners, fold_by_user, weights, _start, rows, *, direct_channel_map=ChannelMap):
    ranker, scorer, foreground = classifiers
    scores = np.zeros((len(rows), len(weights)))
    best = np.zeros(len(rows))
    boxes = np.zeros((len(rows), len(weights), 4))
    counts = np.zeros((len(rows), 2), dtype=np.int16)
    for i, row in enumerate(rows):
        if fold_by_user is None:
            hog, direct = detectors
            refiner = refiners
        else:
            fold = fold_by_user[row.user_id]
            hog, direct = detectors[fold]
            refiner = refiners[fold]
        with Image.open(image_path(photos, row)) as photo:
            prepared = proposal_features(photo, hog, direct, settings, colour, refiner,
                                         direct_channel_map=direct_channel_map)
            if prepared is None:
                continue
            _, refined, raw, crops, vectors, seeds, hog_count = prepared
            cue = proposal_foreground(photo, refined, foreground)
        truth = truth_corners(np.asarray(row.box))
        best[i] = ious_for_boxes(refined, truth).max()
        counts[i] = hog_count, len(refined) - hog_count
        binary = ranker.predict_proba(raw)[:, 1]
        context = np.clip(scorer.predict(crops), 0, 1)
        candidates = np.column_stack((refined, vectors[:, -8], seeds, binary, context))
        base = {weight: vote_scores(candidates, weight, vote_weight) for weight in dict.fromkeys(w[0] for w in weights)}
        for column, (crop_weight, foreground_weight) in enumerate(weights):
            votes, voters = base[crop_weight]
            winner = int((votes + foreground_weight * cue).argmax())
            final = fuse_candidate(refined, seeds, voters, winner, (fusion_setting,))[0]
            boxes[i, column] = final
            scores[i, column] = ious_for_boxes(final[None, :], truth)[0]
    return {"scores": scores, "best": best, "boxes": boxes, "counts": counts}


def write_results(root, saved, previous, files, training_metrics, *, reference_field="foreground_iou"):
    identities = [(row["image_id"], row["user_id"]) for row in saved]
    if identities != [(row["image_id"], row["user_id"]) for row in previous]:
        raise ValueError("The 2,000 test photo IDs differ from the reference pipeline.")
    reference = np.asarray([float(row[reference_field]) for row in previous])
    combined = read_arrays(files, "scores")[:, 0]
    boxes = read_arrays(files, "boxes")[:, 0]
    counts = read_arrays(files, "counts")
    best = read_arrays(files, "best")
    metrics = training_metrics | {
        "test_photos": len(saved), "reference_mean_iou": float(reference.mean()),
        "full_mean_iou": float(combined.mean()), "best_available_mean_iou": float(best.mean()),
        "max_refined_proposals": int(counts.sum(axis=1).max()),
        "mean_iou_gain_ci_95_by_user": mean_gain_interval(combined - reference, [user for _, user in identities], SEED),
        "iou_at_least_0_5": paired_threshold(reference, combined, 0.5, label="full"),
        "iou_at_least_0_75": paired_threshold(reference, combined, 0.75, label="full"),
    }
    temp = root / "predictions.csv.tmp"
    with temp.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("image_id", "user_id", "reference_iou", "full_iou", "best_refined_iou",
                         "hog_proposals", "direct_proposals", *COORDINATES))
        writer.writerows(
            (*identity, *ious, *count, *coords)
            for identity, ious, count, coords in zip(
                identities, np.column_stack((reference, combined, best)), counts, boxes, strict=True,
            )
        )
    temp.replace(root / "predictions.csv")
    save_json(root / "metrics.json", metrics)
    print(json.dumps({key: value for key, value in metrics.items() if key != "tuning_grid"}, indent=2), flush=True)


def finish(args, old, hog, clean, held, tuning, test, folds_by_user, folds, direct_models):
    root, art = args.output_dir, args.artifacts
    photos = args.data_dir / "photos/train"
    direct_final, fold_direct, direct_counts = direct_models
    full = art / "track_a_full"
    first, second, third, final_edges = refinement_paths(art)
    model = joblib.load(full / "model.joblib")
    settings, colour = model["settings"], model["colour"]
    fold_hog = tuple(load_detector(hog / f"boosted_fold_{i + 1}.ubj") for i in range(3))
    fold_refiners = tuple((joblib.load(path), (load_edges(second[i]), load_edges(third[i]))) for i, path in enumerate(first))
    fold_detectors = tuple(zip(fold_hog, fold_direct, strict=True))
    reference = json.loads((old / "vote_fusion" / "metrics.json").read_text())
    vote_weight = reference["geometric_vote_weight"]
    fusion = reference["minimum_neighbor_iou"], reference["movement_fraction"]

    build = partial(
        training_batch, photos, hog / "candidates", old / "candidates",
        fold_hog, fold_direct, folds, settings, colour, fold_refiners,
    )
    clean_boxes = feature_shards(root, "tune_fit_candidates", clean, args.workers, build)
    held_boxes = feature_shards(root, "added_candidates", held, args.workers, build, start_offset=len(clean))
    clean_photos, clean_count = read_candidate_counts(clean_boxes)
    held_photos, held_count = read_candidate_counts(held_boxes)
    if (clean_photos, held_photos) != (len(clean), len(held)):
        raise ValueError("Some training photos had no combined proposals.")
    mining_root = root / "reranker_mining"
    mining_root.mkdir(exist_ok=True)
    fold_rankers = tuple(fit_ranker(mining_root, f"ranker_fold_{i + 1}", clean_boxes, folds, i) for i in range(3))
    all_boxes = clean_boxes + held_boxes
    mined = mine_ranker_negatives(mining_root, all_boxes, folds, fold_rankers, args.workers)
    tune_root = root / "tuning_models"
    classifier, scorer = fit_scores(tune_root, clean_boxes, mined[:len(clean_boxes)], folds, args.workers)
    clean_patches, held_patches = foreground_patches(root, photos, clean, held, args.workers)
    foreground = fit_map(tune_root / "foreground.joblib", clean_patches, args.workers)

    tune_files = feature_shards(root, "tuning", tuning, args.workers, partial(
        score_batch, photos, settings, colour, (classifier, scorer, foreground), vote_weight, fusion,
        fold_detectors, fold_refiners, folds_by_user, WEIGHT_GRID,
    ))
    means = read_arrays(tune_files, "scores").mean(axis=0)
    best = int(means.argmax())
    selected = WEIGHT_GRID[best]
    metadata = {
        "training_photos": len(clean) + len(held), "training_without_tuning_people": len(clean),
        "final_detector_training_windows": direct_counts[0], "fold_detector_training_windows": direct_counts[1:],
        "reranker_fit_proposals": clean_count + held_count, "tuning_photos": len(tuning),
        "tuning_best_available_mean_iou": float(read_arrays(tune_files, "best").mean()),
        "tuning_grid": [
            {"crop_weight": crop, "foreground_weight": fg, "mean_iou": float(mean)}
            for (crop, fg), mean in zip(WEIGHT_GRID, means, strict=True)
        ],
        "selected_crop_weight": selected[0], "selected_foreground_weight": selected[1],
        "selected_tuning_mean_iou": float(means[best]),
    }
    save_json(root / "tuning_metrics.json", metadata)
    print(f"Tuning scored {means[best]:.4f} with crop weight {selected[0]:g} and foreground weight {selected[1]:g}. "
          "Refitting the final models on the full training set.", flush=True)

    final_root = root / "final_models"
    classifier, scorer = fit_scores(final_root, all_boxes, mined, folds, args.workers)
    all_patches = clean_patches + held_patches
    foreground = fit_map(final_root / "foreground.joblib", all_patches, args.workers)
    metadata |= {
        "foreground_contributing_photos": int(read_arrays(all_patches, "contributing_photos").sum()),
        "foreground_training_patches": len(read_arrays(all_patches, "labels")),
    }
    saved = saved_test_rows(test, full / "predictions.csv")
    by_id = {row.image_id: row for row in test}
    rows = [by_id[row["image_id"]] for row in saved]
    test_refiner = model["refiners"], tuple(load_edges(directory) for directory in final_edges)
    final_detectors = load_detector(hog / "boosted_detector.ubj"), direct_final
    files = feature_shards(root, "test", rows, args.workers, partial(
        score_batch, photos, settings, colour, (classifier, scorer, foreground), vote_weight, fusion,
        final_detectors, test_refiner, None, (selected,),
    ))
    previous = load_predictions(art / "track_a_combined_proposals" / "foreground_map" / "predictions.csv")
    write_results(root, saved, previous, files, metadata)
