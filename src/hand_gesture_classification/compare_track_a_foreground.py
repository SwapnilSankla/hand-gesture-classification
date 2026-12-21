"""Test a supervised hand-foreground vote on the fixed combined proposals."""

import csv
import hashlib
import json
from functools import partial

import joblib
import numpy as np
from PIL import Image
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from .compare_track_a_edge_refinement import digest, truth_corners
from .compare_track_a_final_crop_blend import WEIGHTS
from .compare_track_a_refined_crops import read_arrays
from .compare_track_a_rerankers import mean_gain_interval, summarize
from .compare_track_a_vote_fusion import fuse_candidate, paired_threshold, vote_scores
from .refine_track_a_boxes import ious_for_boxes
from .rerank_track_a_rectangles import load_predictions
from .track_a_foreground_map import patch_batch, proposal_foreground
from .train_track_a import image_path
from .train_track_a_full import SEED, feature_shards, save_json, save_model, saved_test_rows


FOREGROUND_WEIGHTS = (0.0, 0.0625, 0.125, 0.25, 0.5, 1.0, 2.0, 4.0)
TOP_K = (5, 20)
COORDINATES = ("left", "top", "right", "bottom")


def fit_map(path, patches, workers):
    if path.is_file():
        return joblib.load(path)
    features, labels, weights = (read_arrays(patches, field) for field in ("features", "labels", "weights"))
    if len(np.unique(labels)) != 2:
        raise ValueError("The foreground model requires both foreground and background patches.")
    print(f"Fitting the foreground map on {len(labels):,} weakly labeled patches.", flush=True)
    with threadpool_limits(limits=workers, user_api="openmp"):
        model = HistGradientBoostingClassifier(
            max_iter=100, max_leaf_nodes=15, min_samples_leaf=50, l2_regularization=2,
            early_stopping=False, random_state=SEED,
        ).fit(features, labels, sample_weight=weights)
    save_model(path, model)
    return model


def score_batch(proposer, read_direct, photos, settings, colour, classifier, scorer, model, fixed_weight,
                vote_weight, fusion_setting, detectors, refiners, folds, direct_cache, weights, start, rows):
    scores = np.zeros((len(rows), len(weights)))
    top = np.zeros((len(rows), len(weights), len(TOP_K)))
    boxes = np.zeros((len(rows), len(weights), 4))
    counts = np.zeros((len(rows), 2), dtype=np.int16)
    oracle = np.zeros(len(rows))
    cached = None if direct_cache is None else read_direct(direct_cache, start)
    for i, row in enumerate(rows):
        if folds is None:
            hog, direct = detectors
            refiner = refiners
        else:
            fold = folds[row.user_id]
            hog, direct = detectors[fold], None
            refiner = refiners[fold]
        with Image.open(image_path(photos, row)) as photo:
            prepared = proposer(photo, hog, direct, settings, colour, refiner, None if cached is None else cached[i])
            if prepared is None:
                continue
            _, refined, raw, crops, vectors, seeds, count_hog = prepared
            foreground = proposal_foreground(photo, refined, model)
        counts[i] = (count_hog, len(refined) - count_hog)
        truth = truth_corners(np.asarray(row.box))
        iou = ious_for_boxes(refined, truth)
        oracle[i] = iou.max()
        classifier_score = classifier.predict_proba(raw)[:, 1]
        crop_score = np.clip(scorer.predict(crops), 0, 1)
        table = np.column_stack((refined, vectors[:, -8], seeds, classifier_score, crop_score))
        votes, voters = vote_scores(table, fixed_weight, vote_weight)
        for column, weight in enumerate(weights):
            order = np.argsort(-(votes + weight * foreground), kind="stable")
            top[i, column] = [iou[order[:k]].max() for k in TOP_K]
            winner = fuse_candidate(refined, seeds, voters, int(order[0]), (fusion_setting,))[0]
            boxes[i, column] = winner
            scores[i, column] = ious_for_boxes(winner[None, :], truth)[0]
    return {"scores": scores, "top": top, "boxes": boxes, "counts": counts, "oracle": oracle}


def tuning_outcome(scores, top):
    end_to_end = scores.mean(axis=0)
    top_means = top.mean(axis=0)
    improved = np.flatnonzero((top_means > top_means[0] + 1e-12).any(axis=1))
    best_challenger = int(end_to_end[1:].argmax()) + 1
    selected = int(improved[end_to_end[improved].argmax()]) if len(improved) else 0
    return selected, best_challenger, {
        str(weight): {
            "winning_mean_iou": float(end_to_end[i]),
            **{f"top_{k}": summarize(top[:, i, j]) for j, k in enumerate(TOP_K)},
        }
        for i, weight in enumerate(FOREGROUND_WEIGHTS)
    }


def report_test(output, saved, previous, files, tuning):
    identities = [(row["image_id"], row["user_id"]) for row in saved]
    if identities != [(row["image_id"], row["user_id"]) for row in previous]:
        raise ValueError("The foreground test uses a different manifest from the combined reference.")
    scores = read_arrays(files, "scores")
    baseline, updated = scores.T
    boxes = read_arrays(files, "boxes")
    counts = read_arrays(files, "counts")
    np.testing.assert_allclose(baseline, [float(row["combined_iou"]) for row in previous], atol=1e-12, rtol=1e-10)
    np.testing.assert_allclose(boxes[:, 0], [[float(row[key]) for key in COORDINATES] for row in previous],
                               atol=1e-12, rtol=1e-10)
    np.testing.assert_allclose(read_arrays(files, "oracle"), [float(row["best_refined_iou"]) for row in previous],
                               atol=1e-12, rtol=1e-10)
    np.testing.assert_array_equal(counts, [[int(row[k]) for k in ("hog_proposals", "direct_proposals")] for row in previous])
    metrics = tuning | {
        "test_photos": len(saved), "reference_mean_iou": float(baseline.mean()), "foreground_mean_iou": float(updated.mean()),
        "test_boxes_changed": int(np.any(boxes[:, 0] != boxes[:, 1], axis=1).sum()),
        "mean_iou_gain_ci_95_by_user": mean_gain_interval(updated - baseline, [user for _, user in identities], SEED),
        "iou_at_least_0_5": paired_threshold(baseline, updated, 0.5, label="foreground"),
        "iou_at_least_0_75": paired_threshold(baseline, updated, 0.75, label="foreground"),
    }
    temp = output / "predictions.csv.tmp"
    with temp.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("image_id", "user_id", "combined_iou", "foreground_iou", *COORDINATES))
        writer.writerows((*identity, *pair, *coords)
                         for identity, pair, coords in zip(identities, scores, boxes[:, 1], strict=True))
    temp.replace(output / "predictions.csv")
    save_json(output / "metrics.json", metrics)
    print(json.dumps({key: value for key, value in metrics.items() if key != "tuning_by_weight"}, indent=2), flush=True)


def foreground_trial(root, training, tuning, test, test_manifest, fold_by_user, direct_cache, workers,
                     proposer, read_direct, photos, settings, colour, classifier, scorer, vote_weight, fusion_setting,
                     fold_detectors, fold_refiners, final_detectors, final_refiner):
    output = root / "foreground_map"
    output.mkdir(exist_ok=True)
    fixed_weight = json.loads((root / "metrics.json").read_text())["selected_blend_weight"]
    if not training or {row.user_id for row in training} & {row.user_id for row in (*tuning, *test)}:
        raise ValueError("Foreground training requires people outside both evaluation sets.")
    config = {
        "schema": 1, "training_photos": len(training), "weights": list(FOREGROUND_WEIGHTS),
        "training_ids_sha256": hashlib.sha256("\n".join(row.image_id for row in training).encode()).hexdigest(),
        "source_sha256": {name: digest(root / name) for name in ("run.json", "metrics.json", "ranker.joblib", "final_crop.joblib")},
    }
    configuration = output / "run.json"
    if configuration.exists() and json.loads(configuration.read_text()) != config:
        raise ValueError("The foreground checkpoints belong to a different sample or combined pipeline.")
    save_json(configuration, config)
    patches = feature_shards(output, "patches", training, workers, partial(patch_batch, photos))
    model = fit_map(output / "foreground.joblib", patches, workers)
    shared = partial(
        score_batch, proposer, read_direct, photos, settings, colour, classifier, scorer, model, fixed_weight,
        vote_weight, fusion_setting,
    )
    tune = feature_shards(output, "tuning", tuning, workers, partial(
        shared, fold_detectors, fold_refiners, fold_by_user, direct_cache, FOREGROUND_WEIGHTS,
    ))
    scores, top = (read_arrays(tune, key) for key in ("scores", "top"))
    prior = sorted((root / "tuning").glob("*.npz"))
    expected = read_arrays(prior, "scores")[:, WEIGHTS.index(fixed_weight)]
    np.testing.assert_allclose(scores[:, 0], expected, atol=1e-12, rtol=1e-10)
    np.testing.assert_allclose(read_arrays(tune, "oracle"), read_arrays(prior, "coverage")[:, 1],
                               atol=1e-12, rtol=1e-10)
    audit = sorted((root / "graded_ranker" / "tuning").glob("*.npz"))
    if [path.name for path in audit] == [path.name for path in prior]:
        fixed_top = read_arrays(audit, "fixed_top")[:, 1:3]
        np.testing.assert_allclose(top[:, 0], fixed_top, atol=1e-12, rtol=1e-10)
    selected, challenger, tuned = tuning_outcome(scores, top)
    labels = read_arrays(patches, "labels")
    tuning_metrics = {
        "training_photos": len(training), "training_users": len({row.user_id for row in training}),
        "contributing_training_photos": int(read_arrays(patches, "contributing_photos").sum()),
        "foreground_patches": int(labels.sum()), "background_patches": int(len(labels) - labels.sum()),
        "tuning_photos": len(tuning), "selected_weight": FOREGROUND_WEIGHTS[selected],
        "best_nonzero_by_winning_iou": FOREGROUND_WEIGHTS[challenger], "tuning_by_weight": tuned,
        "test_evaluated": bool(selected),
    }
    save_json(output / "tuning_metrics.json", tuning_metrics)
    if not selected:
        print("No foreground weight improved either tuning shortlist. The test comparison was skipped.", flush=True)
        print(json.dumps(tuning_metrics, indent=2), flush=True)
        return
    print(f"Selected foreground weight {FOREGROUND_WEIGHTS[selected]:g} after a tuning shortlist gain. "
          "Scoring the fixed test photos.", flush=True)
    saved = saved_test_rows(test, test_manifest)
    by_id = {row.image_id: row for row in test}
    rows = [by_id[row["image_id"]] for row in saved]
    files = feature_shards(output, "test", rows, workers, partial(
        shared, final_detectors, final_refiner, None, None, (0.0, FOREGROUND_WEIGHTS[selected]),
    ))
    report_test(output, saved, load_predictions(root / "predictions.csv"), files, tuning_metrics)
