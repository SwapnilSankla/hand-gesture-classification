"""Learn when a fused alternative should replace the combined pipeline's winner."""

import csv
import hashlib
import json
from dataclasses import dataclass
from functools import partial

import joblib
import numpy as np
from PIL import Image
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from .compare_track_a_edge_refinement import digest, truth_corners
from .compare_track_a_final_crop_blend import WEIGHTS
from .compare_track_a_refined_crops import read_arrays
from .compare_track_a_rerankers import mean_gain_interval
from .compare_track_a_vote_fusion import fuse_candidate, paired_threshold, vote_scores
from .refine_track_a_boxes import ious_for_boxes
from .rerank_track_a_rectangles import load_predictions
from .track_a_challenger_colour import boundary_features
from .train_track_a import image_path
from .train_track_a_full import SEED, feature_shards, save_json, save_model


THRESHOLDS = (None, 0.0, 0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.10, 0.15, 0.20, 0.30)
COORDINATES = ("left", "top", "right", "bottom")
GEOMETRY_COLUMNS = 29
BOUNDARY_COLUMNS = 28
ARMS = ("challenger", "challenger_colour")


def compare_options(photo, prepared, classifier, scorer, fixed_weight, vote_weight, fusion_setting):
    _, refined, raw, crops, vectors, seeds, _ = prepared
    binary = classifier.predict_proba(raw)[:, 1]
    context = np.clip(scorer.predict(crops), 0, 1)
    candidates = np.column_stack((refined, vectors[:, -8], seeds, binary, context))
    votes, voters = vote_scores(candidates, fixed_weight, vote_weight)
    order = np.argsort(-votes, kind="stable")
    fused = np.asarray([
        fuse_candidate(refined, seeds, voters, index, (fusion_setting,))[0] for index in order
    ])
    ranks = np.arange(1, len(order) + 1, dtype=np.int16)
    size = fused[:, 2:] - fused[:, :2]
    individual = np.column_stack((
        fused, size, binary[order], context[order], votes[order],
        (votes - binary - fixed_weight * context)[order],
        vectors[order, -8], vectors[order, -6], ranks / len(ranks), raw[order, -1],
    ))
    geometry = np.column_stack((individual, individual - individual[0], ious_for_boxes(fused, fused[0])))
    boundary = boundary_features(photo, fused, fused[0])
    return fused, geometry.astype(np.float32), np.column_stack((boundary, boundary - boundary[0])), ranks


def batch(proposer, read_direct, photos, settings, colour, classifier, scorer, fixed_weight, vote_weight,
          fusion_setting, detectors, refiners, fold_by_user, direct_cache, start, rows):
    direct = None if direct_cache is None else read_direct(direct_cache, start)
    boxes, geometry, boundary, ranks, scores, best = [], [], [], [], [], []
    for i, row in enumerate(rows):
        if fold_by_user is None:
            hog_model, direct_model = detectors
            refiner = refiners
        else:
            fold = fold_by_user[row.user_id]
            hog_model, direct_model = detectors[fold]
            refiner = refiners[fold]
        truth = truth_corners(np.asarray(row.box))
        with Image.open(image_path(photos, row)) as photo:
            prepared = proposer(photo, hog_model, direct_model, settings, colour, refiner,
                                None if direct is None else direct[i])
            if prepared is None:
                boxes.append(np.zeros((1, 4)))
                geometry.append(np.zeros((1, GEOMETRY_COLUMNS), dtype=np.float32))
                boundary.append(np.zeros((1, BOUNDARY_COLUMNS), dtype=np.float32))
                ranks.append(np.ones(1, dtype=np.int16))
                scores.append(np.zeros(1))
                best.append(0.0)
                continue
            choices, features, cue, order = compare_options(
                photo, prepared, classifier, scorer, fixed_weight, vote_weight, fusion_setting,
            )
        boxes.append(choices)
        geometry.append(features)
        boundary.append(cue)
        ranks.append(order)
        scores.append(ious_for_boxes(choices, truth))
        best.append(float(ious_for_boxes(prepared[1], truth).max()))
    return {
        "boxes": np.concatenate(boxes), "geometry": np.concatenate(geometry),
        "boundary": np.concatenate(boundary), "ranks": np.concatenate(ranks),
        "ious": np.concatenate(scores), "refined_best": np.asarray(best),
        "counts": np.asarray([len(photo) for photo in scores]),
    }


@dataclass
class CandidatePairs:
    boxes: np.ndarray
    geometry: np.ndarray
    boundary: np.ndarray
    ranks: np.ndarray
    ious: np.ndarray
    refined_best: np.ndarray
    counts: np.ndarray

    @property
    def first(self):
        return np.r_[0, self.counts.cumsum()[:-1]]

    def features(self, with_colour):
        return np.column_stack((self.geometry, self.boundary)) if with_colour else self.geometry


def read_pairs(files):
    return CandidatePairs(*(read_arrays(files, field) for field in (
        "boxes", "geometry", "boundary", "ranks", "ious", "refined_best", "counts",
    )))


def fit_challenger(path, pairs, with_colour):
    if path.is_file():
        return joblib.load(path)
    alternatives = pairs.ranks > 1
    targets = pairs.ious - np.repeat(pairs.ious[pairs.first], pairs.counts)
    weights = np.repeat(100 / np.maximum(1, pairs.counts - 1), pairs.counts)
    print(f"Fitting {path.stem} on {alternatives.sum():,} alternative boxes.", flush=True)
    model = HistGradientBoostingRegressor(
        max_iter=150, max_leaf_nodes=15, min_samples_leaf=80, l2_regularization=5,
        early_stopping=False, random_state=SEED,
    ).fit(pairs.features(with_colour)[alternatives], targets[alternatives], sample_weight=weights[alternatives])
    save_model(path, model)
    return model


def selections(pairs, model, with_colour, thresholds):
    predicted = model.predict(pairs.features(with_colour))
    predicted[pairs.first] = -np.inf
    chosen = np.zeros((len(pairs.counts), len(thresholds)), dtype=np.intp)
    for i, (start, count) in enumerate(zip(pairs.first, pairs.counts, strict=True)):
        best = start + int(predicted[start:start + count].argmax())
        chosen[i] = [best if threshold is not None and predicted[best] > threshold else start for threshold in thresholds]
    return chosen


def tuning_choice(pairs, models):
    names = ("no_switch", *map(str, THRESHOLDS[1:]))
    results, selected = {}, {}
    for i, (name, model) in enumerate(zip(ARMS, models, strict=True)):
        picks = selections(pairs, model, bool(i), THRESHOLDS)
        means = pairs.ious[picks].mean(axis=0)
        best = int(means.argmax())
        compared = best or 1 + int(means[1:].argmax())
        results[name] = {
            "mean_iou_by_threshold": dict(zip(names, means.tolist(), strict=True)),
            "selected_threshold": THRESHOLDS[best], "compared_threshold": THRESHOLDS[compared],
            "selected_tuning_mean_iou": float(means[best]),
        }
        selected[name] = THRESHOLDS[compared]
    return results, selected


def test_report(output, saved, previous, pairs, models, tuning, thresholds):
    identities = [(row["image_id"], row["user_id"]) for row in saved]
    if identities != [(row["image_id"], row["user_id"]) for row in previous]:
        raise ValueError("The saved pipeline uses a different test manifest.")
    baseline = pairs.ious[pairs.first]
    np.testing.assert_allclose(baseline, [float(row["combined_iou"]) for row in previous], atol=1e-12, rtol=1e-10)
    np.testing.assert_allclose(pairs.boxes[pairs.first], [[float(row[key]) for key in COORDINATES] for row in previous],
                               atol=1e-12, rtol=1e-10)
    np.testing.assert_allclose(pairs.refined_best, [float(row["best_refined_iou"]) for row in previous],
                               atol=1e-12, rtol=1e-10)
    np.testing.assert_array_equal(pairs.counts, [
        max(1, int(row["hog_proposals"]) + int(row["direct_proposals"])) for row in previous
    ])
    metrics = tuning | {
        "test_photos": len(saved), "reference_mean_iou": float(baseline.mean()),
        "maximum_test_proposals": int(pairs.counts.max()),
    }
    picks = []
    for i, (name, model) in enumerate(zip(ARMS, models, strict=True)):
        chosen = selections(pairs, model, bool(i), (thresholds[name],))[:, 0]
        picks.append(chosen)
        selected = pairs.ious[chosen]
        ranks = pairs.ranks[chosen]
        deeper = ranks > 20
        gain = selected - baseline
        metrics[name] = {
            "mean_iou": float(selected.mean()), "changed_winners": int((ranks > 1).sum()),
            "below_rank_20_winners": int(deeper.sum()),
            "below_rank_20_improved": int((deeper & (gain > 1e-12)).sum()),
            "below_rank_20_worsened": int((deeper & (gain < -1e-12)).sum()),
            "mean_iou_gain_ci_95_by_user": mean_gain_interval(gain, [user for _, user in identities], SEED),
            "iou_at_least_0_5": paired_threshold(baseline, selected, 0.5, label="challenger"),
            "iou_at_least_0_75": paired_threshold(baseline, selected, 0.75, label="challenger"),
        }
    temp = output / "predictions.csv.tmp"
    with temp.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        fields = tuple(field for arm in ARMS for field in (
            f"{arm}_iou", f"{arm}_rank", *(f"{arm}_{side}" for side in COORDINATES)
        ))
        writer.writerow(("image_id", "user_id", "combined_iou", *fields))
        for i, identity in enumerate(identities):
            entries = tuple(
                value for group in picks for value in (pairs.ious[group[i]], pairs.ranks[group[i]], *pairs.boxes[group[i]])
            )
            writer.writerow((*identity, baseline[i], *entries))
    temp.replace(output / "predictions.csv")
    save_json(output / "metrics.json", metrics)
    print(json.dumps(metrics, indent=2), flush=True)


def challenger_trial(root, training, tuning, test, saved, fold_by_user, direct_cache, workers,
                     proposer, read_direct, photos, settings, colour, classifier, scorer, vote_weight, fusion_setting,
                     fold_detectors, fold_refiners, final_detectors, final_refiner, direct_models):
    output = root / "challenger"
    output.mkdir(exist_ok=True)
    before = json.loads((root / "metrics.json").read_text())
    fixed_weight = before["selected_blend_weight"]
    config = {
        "schema": 1, "training_photos": len(training), "thresholds": list(THRESHOLDS),
        "training_ids_sha256": hashlib.sha256("\n".join(row.image_id for row in training).encode()).hexdigest(),
        "source_sha256": [
            digest(path) for path in (
                root / "run.json", root / "metrics.json", root / "predictions.csv",
                root / "ranker.joblib", root / "final_crop.joblib", *direct_models,
            )
        ],
    }
    manifest = output / "run.json"
    if manifest.exists() and json.loads(manifest.read_text()) != config:
        raise ValueError("The challenger checkpoints use a different training split or pipeline.")
    save_json(manifest, config)
    shared = partial(
        batch, proposer, read_direct, photos, settings, colour, classifier, scorer, fixed_weight, vote_weight, fusion_setting,
    )
    print(f"Building challengers from {len(training):,} photos of {len({row.user_id for row in training}):,} held-out people.",
          flush=True)
    train_files = feature_shards(output, "training", training, workers, partial(
        shared, fold_detectors, fold_refiners, fold_by_user, None,
    ))
    pairs = read_pairs(train_files)
    training_alternatives = int((pairs.ranks > 1).sum())
    with threadpool_limits(limits=workers, user_api="openmp"):
        models = tuple(fit_challenger(output / f"{name}.joblib", pairs, bool(i)) for i, name in enumerate(ARMS))
    del pairs

    tune_files = feature_shards(output, "tuning", tuning, workers, partial(
        shared, fold_detectors, fold_refiners, fold_by_user, direct_cache,
    ))
    tune = read_pairs(tune_files)
    prior_tuning = read_arrays(sorted((root / "tuning").glob("*.npz")), "scores")[:, WEIGHTS.index(fixed_weight)]
    np.testing.assert_allclose(tune.ious[tune.first], prior_tuning, atol=1e-12, rtol=1e-10)
    with threadpool_limits(limits=workers, user_api="openmp"):
        searched, thresholds = tuning_choice(tune, models)
    tuning_metrics = {
        "training_photos": len(training), "training_users": len({row.user_id for row in training}),
        "training_alternatives": training_alternatives, "tuning_photos": len(tuning),
        "reference_tuning_mean_iou": float(prior_tuning.mean()), "tuning_results": searched,
    }
    save_json(output / "tuning_metrics.json", tuning_metrics)
    print(json.dumps(tuning_metrics, indent=2), flush=True)

    test_files = feature_shards(output, "test", test, workers, partial(
        shared, final_detectors, final_refiner, None, None,
    ))
    with threadpool_limits(limits=workers, user_api="openmp"):
        test_report(output, saved, load_predictions(root / "predictions.csv"), read_pairs(test_files),
                    models, tuning_metrics, thresholds)
