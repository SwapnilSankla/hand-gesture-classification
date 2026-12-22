"""Compare box selection rules on a frozen detector, refiner, and reranker."""

import csv
import json
from dataclasses import dataclass
from functools import partial

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold
from sklearn.tree import DecisionTreeRegressor
from threadpoolctl import threadpool_limits

from .compare_track_a_context_detector_rerank import scored_candidates
from .compare_track_a_edge_refinement import digest, truth_corners
from .compare_track_a_final_crop_blend import WEIGHTS
from .compare_track_a_refined_crops import read_arrays
from .compare_track_a_rerankers import mean_gain_interval, summarize
from .refine_track_a_boxes import ious_for_boxes
from .rerank_track_a_rectangles import load_predictions
from .train_track_a_full import SEED, feature_shards, save_json, save_model


CONSENSUS_WEIGHTS = (0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 1.2)
TREE_DEPTHS = (1, 2, 3)
CORRECTION_WEIGHTS = (0.25, 0.5, 1.0, 2.0)


def cache_batch(score_args, _start, rows):
    data = []
    for row in rows:
        candidates = scored_candidates(*score_args, row)
        if candidates is None:
            # A zero-overlap placeholder preserves the photo and its only possible score.
            data.append(np.zeros((1, 9)))
            continue
        boxes, margins, seeds, classifier, crop = candidates
        iou = ious_for_boxes(boxes, truth_corners(np.asarray(row.box)))
        data.append(np.column_stack((boxes, margins, seeds, classifier, crop, iou)))
    return {"candidates": np.concatenate(data), "counts": np.asarray([len(photo) for photo in data])}


def cache_photos(output, name, rows, score_args, workers):
    files = feature_shards(output, name, rows, workers, partial(cache_batch, score_args))
    return read_cached_photos(files)


def read_cached_photos(files):
    counts = read_arrays(files, "counts")
    return np.split(read_arrays(files, "candidates"), counts.cumsum()[:-1])


def distinct_seed_voters(seeds, order, limit=5):
    _, first = np.unique(seeds[order], return_index=True)
    return order[np.sort(first)[:limit]]


def photo_support(boxes, seeds, order):
    if len(boxes) == 1:
        return np.zeros(1)
    # Each seed contributes at most one of the best proposals to the vote.
    voters = distinct_seed_voters(seeds, order)
    overlaps = np.column_stack([ious_for_boxes(boxes, boxes[voter]) for voter in voters])
    independent = seeds[:, None] != seeds[voters][None, :]
    return (overlaps * independent).sum(axis=1) / np.maximum(independent.sum(axis=1), 1)


def top_gap(values):
    if len(values) == 1:
        return 0.0
    best = np.partition(values, -2)[-2:]
    return best[1] - best[0]


@dataclass
class Photo:
    base: np.ndarray
    support: np.ndarray
    iou: np.ndarray
    alternatives: np.ndarray
    gate_features: np.ndarray
    top: np.ndarray
    box_features: np.ndarray


def describe(candidates, weights, fixed_weight):
    boxes = candidates[:, :4]
    margin, seed, classifier, crop, iou = candidates[:, 4:].T
    base = classifier + fixed_weight * crop
    order = np.argsort(-base, kind="stable")
    top = order[:20]
    support = photo_support(boxes, seed, order)
    alternatives = (classifier[:, None] + crop[:, None] * weights).argmax(axis=0)
    class_best, crop_best = classifier.argmax(), crop.argmax()
    agreement = ious_for_boxes(boxes[[class_best]], boxes[crop_best])[0] if len(boxes) > 1 else 1.0
    gate_features = np.r_[
        top_gap(classifier), top_gap(crop), top_gap(base), agreement,
        classifier[alternatives], crop[alternatives], support[alternatives],
    ]
    features = np.column_stack((
        classifier, crop, base - base[order[0]], margin, seed,
        support, boxes, boxes[:, 2:] - boxes[:, :2],
        np.full(len(boxes), agreement),
    ))
    return Photo(base, support, iou, alternatives, gate_features, top, features[top])


def fixed_results(data, weights):
    results = []
    for photo in data:
        classifier, crop, iou = photo[:, -3:].T
        selected = (classifier[:, None] + crop[:, None] * weights).argmax(axis=0)
        results.append(np.r_[iou[selected], iou.max()])
    return np.asarray(results)


def train_tree(depth, photos, outcomes, baseline_column):
    return DecisionTreeRegressor(max_depth=depth, min_samples_leaf=80, random_state=SEED).fit(
        np.stack([photo.gate_features for photo in photos]), outcomes - outcomes[:, [baseline_column]],
    )


def tree_choices(model, photos, baseline_column):
    estimates = model.predict(np.stack([photo.gate_features for photo in photos]))
    best = estimates.argmax(axis=1)
    return np.where(estimates[np.arange(len(best)), best] > 0.005, best, baseline_column)


def train_correction(photos):
    features = np.concatenate([photo.box_features for photo in photos])
    targets = np.concatenate([photo.iou[photo.top] - photo.iou[photo.top[0]] for photo in photos])
    weights = np.repeat([20 / len(photo.top) for photo in photos], [len(photo.top) for photo in photos])
    return HistGradientBoostingRegressor(
        max_iter=100, max_leaf_nodes=7, min_samples_leaf=75, l2_regularization=5,
        early_stopping=False, random_state=SEED,
    ).fit(features, targets, sample_weight=weights)


def correction_choices(model, photos, weights):
    predictions = model.predict(np.concatenate([photo.box_features for photo in photos]))
    starts = np.cumsum([len(photo.top) for photo in photos])[:-1]
    return np.asarray([
        photo.iou[photo.top[(photo.base[photo.top, None] + gains[:, None] * weights).argmax(axis=0)]]
        for photo, gains in zip(photos, np.split(predictions, starts), strict=True)
    ])


def consensus_choices(photos):
    return np.asarray([
        photo.iou[(photo.base[:, None] + photo.support[:, None] * CONSENSUS_WEIGHTS).argmax(axis=0)]
        for photo in photos
    ])


def tune_rules(photos, outcomes, groups, baseline_column, workers):
    consensus = consensus_choices(photos)
    trees = np.empty((len(photos), len(TREE_DEPTHS)))
    correction = np.empty((len(photos), len(CORRECTION_WEIGHTS)))
    with threadpool_limits(limits=workers, user_api="openmp"):
        for train, held in GroupKFold(n_splits=5).split(outcomes, groups=groups):
            train_photos = [photos[i] for i in train]
            held_photos = [photos[i] for i in held]
            for column, depth in enumerate(TREE_DEPTHS):
                model = train_tree(depth, train_photos, outcomes[train], baseline_column)
                choices = tree_choices(model, held_photos, baseline_column)
                trees[held, column] = outcomes[held, choices]
            model = train_correction(train_photos)
            correction[held] = correction_choices(model, held_photos, CORRECTION_WEIGHTS)
    return {
        "adaptive_weight": dict(zip(TREE_DEPTHS, trees.mean(axis=0).tolist(), strict=True)),
        "geometric_consensus": dict(zip(CONSENSUS_WEIGHTS, consensus.mean(axis=0).tolist(), strict=True)),
        "learned_score_correction": dict(zip(CORRECTION_WEIGHTS, correction.mean(axis=0).tolist(), strict=True)),
    }


def test_report(output, saved, baseline, oracle, results, tuning):
    users = [row["user_id"] for row in saved]
    base_hits = baseline >= 0.5
    metrics = tuning | {"test_photos": len(saved), "fixed": summarize(baseline), "best_available": summarize(oracle)}
    for name, scores in results.items():
        hits = scores >= 0.5
        metrics[name] = summarize(scores) | {
            "mean_iou_gain_ci_95_by_user": mean_gain_interval(scores - baseline, users, SEED),
            "reference_misses_recovered": int((~base_hits & hits).sum()),
            "reference_hits_lost": int((base_hits & ~hits).sum()),
        }
    path = output / "predictions.csv"
    temp = path.with_suffix(".csv.tmp")
    with temp.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("image_id", "user_id", "fixed", "best_available", *results))
        writer.writerows(
            (row["image_id"], row["user_id"], *scores)
            for row, scores in zip(saved, np.column_stack((baseline, oracle, *results.values())), strict=True)
        )
    temp.replace(path)
    save_json(output / "metrics.json", metrics)
    print(json.dumps(metrics, indent=2), flush=True)


def selection_trial(root, saved, rows, tuning_rows, test_args, tuning_args, workers, tune_only):
    previous = load_predictions(root / "predictions.csv")
    ids = [(row["image_id"], row["user_id"]) for row in saved]
    if ids != [(row["image_id"], row["user_id"]) for row in previous]:
        raise ValueError("The saved reranker uses a different test manifest.")
    fixed_weight = json.loads((root / "metrics.json").read_text())["selected_weight"]
    weights = np.asarray(sorted({1.0, 2.0, 4.0, fixed_weight}))
    fixed_column = int(np.flatnonzero(weights == fixed_weight)[0])
    output = root / "selection_trials"
    output.mkdir(exist_ok=True)
    config = {
        "schema": 1, "fixed_weight": fixed_weight,
        "source_sha256": {name: digest(root / name) for name in ("run.json", "predictions.csv", "ranker.joblib", "final_crop.joblib")},
    }
    cache_config = output / "run.json"
    if cache_config.exists() and json.loads(cache_config.read_text()) != config:
        raise ValueError("The selection cache belongs to a different reranker.")
    save_json(cache_config, config)
    tuning_data = cache_photos(output, "tuning", tuning_rows, tuning_args, workers)
    replay = fixed_results(tuning_data, WEIGHTS)
    expected = read_arrays(sorted((root / "tuning").glob("*.npz")), "scores")
    np.testing.assert_allclose(replay, expected, atol=1e-12, rtol=1e-10)
    photos = [describe(data, weights, fixed_weight) for data in tuning_data]
    outcomes = fixed_results(tuning_data, weights)[:, :-1]
    base = outcomes[:, fixed_column]
    best_weight_per_photo = outcomes.max(axis=1)
    tuning = {
        "tuning_photos": len(photos),
        "fixed_weight": fixed_weight,
        "fixed_tuning": summarize(base),
        "tested_fixed_weights": dict(zip(map(str, weights), outcomes.mean(axis=0).tolist(), strict=True)),
        "best_weight_per_photo_tuning": summarize(best_weight_per_photo),
        "tuning_misses_recoverable_by_switching_weights": int(((base < 0.5) & (best_weight_per_photo >= 0.5)).sum()),
    }
    print(f"Fixed tuning mean IoU {base.mean():.4f}, best weight per photo {best_weight_per_photo.mean():.4f}.", flush=True)
    search = tune_rules(photos, outcomes, [row.user_id for row in tuning_rows], fixed_column, workers)
    chosen = {name: max(scores, key=scores.get) for name, scores in search.items()}
    fixed_and_chosen = {"fixed": float(base.mean())} | {name: scores[chosen[name]] for name, scores in search.items()}
    tuning |= {
        "search_tuning_mean_iou": search, "chosen_settings": chosen, "chosen_tuning_mean_iou": fixed_and_chosen,
        "tuning_winner": max(fixed_and_chosen, key=fixed_and_chosen.get),
    }
    save_json(output / "tuning_metrics.json", tuning)
    print(json.dumps(tuning, indent=2), flush=True)
    if tune_only:
        return

    tree = train_tree(chosen["adaptive_weight"], photos, outcomes, fixed_column)
    with threadpool_limits(limits=workers, user_api="openmp"):
        correction = train_correction(photos)
    save_model(output / "adaptive_weight.joblib", tree)
    save_model(output / "learned_score_correction.joblib", correction)
    test_data = cache_photos(output, "test", rows, test_args, workers)
    replay = fixed_results(test_data, weights)
    expected = np.asarray([[float(row[key]) for key in ("boosted_blend", "best_available")] for row in previous])
    np.testing.assert_allclose(replay[:, [fixed_column, -1]], expected, atol=1e-12, rtol=1e-10)
    test = [describe(data, weights, fixed_weight) for data in test_data]
    selected = tree_choices(tree, test, fixed_column)
    with threadpool_limits(limits=workers, user_api="openmp"):
        results = {
            "adaptive_weight": replay[np.arange(len(test)), selected],
            "geometric_consensus": consensus_choices(test)[:, CONSENSUS_WEIGHTS.index(chosen["geometric_consensus"])],
            "learned_score_correction": correction_choices(correction, test, (chosen["learned_score_correction"],))[:, 0],
        }
    test_report(output, saved, *expected.T, results, tuning)
