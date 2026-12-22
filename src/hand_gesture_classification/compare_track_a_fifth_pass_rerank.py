"""Score alternative Track A boxes by their gain after fifth-pass refinement."""

import csv
import json

import numpy as np
from threadpoolctl import threadpool_limits
from xgboost import XGBRegressor

from .compare_track_a_edge_refinement import fit_edge_models
from .compare_track_a_final_crop_blend import load_edges
from .compare_track_a_fourth_pass_rerank import MIN_HEADROOM, held_out_edges, lists, measure_coverage, replay
from .compare_track_a_refined_crops import read_arrays
from .compare_track_a_rerankers import mean_gain_interval
from .compare_track_a_vote_fusion import paired_threshold
from .refine_track_a_boxes import TRAIN_MIN_IOU
from .rerank_track_a_rectangles import load_predictions
from .track_a_full_combined_finish import COORDINATES
from .train_track_a_full import SEED, save_json, save_model

SWITCH_THRESHOLDS = (None, 0.0, 0.02, 0.04, 0.06, 0.10, 0.15, 0.20)
DEPTH = 20


def fold_models(root, fifth, training, overlap, folds, workers):
    files = sorted((fifth / "training").glob("*.npz"))
    groups = np.asarray([folds[row.user_id] for row in training])[overlap >= TRAIN_MIN_IOU]
    targets = read_arrays(files, "targets")
    if len(groups) != len(targets):
        raise ValueError("The fifth-pass targets must match the person-held-out winners.")
    with threadpool_limits(limits=workers, user_api="openmp"):
        return tuple(fit_edge_models(root / f"fifth_fold_{fold + 1}", files, targets, groups != fold)
                     for fold in range(3))


def train_gain(root, files, workers):
    path = root / "gain_model.joblib"
    overlaps = read_arrays(files, "iou")
    valid = overlaps[:, 1:] >= 0
    if path.is_file():
        from joblib import load

        return load(path), int(valid.sum())
    features = read_arrays(files, "features")[:, 1:][valid]
    gains = (overlaps[:, 1:] - overlaps[:, :1])[valid]
    weights = (valid / np.maximum(valid.sum(axis=1, keepdims=True), 1))[valid]
    print(f"Fitting the candidate gain model on {len(gains):,} alternatives.", flush=True)
    model = XGBRegressor(
        objective="reg:squarederror", tree_method="hist", max_bin=64, max_depth=5, n_estimators=320,
        learning_rate=0.045, colsample_bytree=0.55, subsample=0.85, n_jobs=workers, random_state=SEED,
    ).fit(features, gains, sample_weight=weights / weights.mean())
    save_model(path, model)
    return model, len(gains)


def best_challengers(model, data):
    crops = data["features"][:, 1:]
    boxes = data["boxes"][:, 1:]
    valid = (boxes[..., 2:] > boxes[..., :2]).all(axis=2)
    gains = np.full(valid.shape, -np.inf)
    if valid.any():
        gains[valid] = model.predict(crops[valid])
    best = gains.argmax(axis=1)
    return best + 1, gains[np.arange(len(best)), best]


def select(best, gains, threshold):
    return np.zeros(len(best), dtype=int) if threshold is None else np.where(gains > threshold, best, 0)


def write_results(root, rows, data, indices, report):
    owners = np.arange(len(rows))
    before = np.maximum(data["iou"][:, 0], 0)
    after = np.maximum(data["iou"][owners, indices], 0)
    boxes = data["boxes"][owners, indices]
    report |= {
        "test_photos": len(rows), "reference_mean_iou": float(before.mean()), "reranked_mean_iou": float(after.mean()),
        "changed_winners": int((indices > 0).sum()), "chosen_below_rank_five": int((indices >= 5).sum()),
        "mean_iou_gain_ci_95_by_user": mean_gain_interval(after - before, [row.user_id for row in rows], SEED),
        "iou_at_least_0_5": paired_threshold(before, after, 0.5, label="reranked"),
        "iou_at_least_0_75": paired_threshold(before, after, 0.75, label="reranked"),
    }
    temp = root / "predictions.csv.tmp"
    with temp.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("image_id", "user_id", "reference_iou", "reranked_iou", "chosen_rank", *COORDINATES))
        writer.writerows((row.image_id, row.user_id, a, b, rank + 1, *box)
                         for row, a, b, rank, box in zip(rows, before, after, indices, boxes, strict=True))
    temp.replace(root / "predictions.csv")
    save_json(root / "metrics.json", report)
    print(json.dumps(report, indent=2), flush=True)


def run_fifth(args, root, fourth, fifth, training, tuning, test, folds, cache, selectors, detector_folds,
              refiner_folds, final_detector, final_refiner, fourth_edges):
    strength = json.loads((fifth / "tuning_metrics.json").read_text())["selected_strength"]
    edge_models = load_edges(fifth / "edge_models")
    tuning_data = lists(cache(
        "tuning", tuning, selectors[0], detector_folds, refiner_folds, (fourth_edges,) * 3, folds, DEPTH,
        fifth=((edge_models,) * 3, strength),
    ))
    original = sorted((fifth / "tuning").glob("*.npz"))
    reference_index = json.loads((fifth / "run.json").read_text())["strengths"].index(strength)
    replay(tuning_data, read_arrays(original, "scores")[:, reference_index], read_arrays(original, "boxes")[:, reference_index])
    coverage = measure_coverage(tuning_data)
    report = {"tuning_photos": len(tuning), "tuning_coverage_after_fifth_pass": coverage}
    save_json(root / "coverage.json", report)
    print(json.dumps(report, indent=2), flush=True)
    if coverage["20"]["best_mean_iou"] - coverage["1"]["best_mean_iou"] < MIN_HEADROOM:
        return

    prior = sorted((args.artifacts / "track_a_fourth_pass_rerank/training").glob("*.npz"))
    iou = read_arrays(prior, "iou")[:, 0]
    fourth_folds = held_out_edges(root, fourth, training, folds, args.workers)
    fifth_folds = fold_models(root, fifth, training, iou, folds, args.workers)
    files = cache(
        "training", training, selectors[2], detector_folds, refiner_folds, fourth_folds, folds, DEPTH,
        fifth=(fifth_folds, strength),
    )
    scorer, examples = train_gain(root, files, args.workers)
    best, gains = best_challengers(scorer, tuning_data)
    owners = np.arange(len(tuning))
    means = np.array([
        np.maximum(tuning_data["iou"][owners, select(best, gains, threshold)], 0).mean()
        for threshold in SWITCH_THRESHOLDS
    ])
    selected = int(means.argmax())
    compared = selected or (1 + int(means[1:].argmax()))
    report |= {
        "training_photos": len(training), "training_users": len({row.user_id for row in training}),
        "training_alternatives": examples,
        "selected_threshold": SWITCH_THRESHOLDS[selected], "tested_threshold": SWITCH_THRESHOLDS[compared],
        "tuning_by_threshold": dict(zip(
            ("disabled" if threshold is None else str(threshold) for threshold in SWITCH_THRESHOLDS), means.tolist(), strict=True,
        )),
    }
    save_json(root / "tuning_metrics.json", report)
    print(json.dumps(report, indent=2), flush=True)

    saved = load_predictions(fifth / "predictions.csv")
    by_id = {row.image_id: row for row in test}
    rows = [by_id[row["image_id"]] for row in saved]
    if len(rows) != 2000 or len({row.image_id for row in rows}) != 2000 or any(
        row.user_id != item["user_id"] for row, item in zip(rows, saved, strict=True)
    ):
        raise ValueError("The test photo identities differ from the fifth-pass run.")
    test_data = lists(cache(
        "test", rows, selectors[1], (final_detector,), (final_refiner,), (fourth_edges,), None, DEPTH,
        fifth=((edge_models,), strength),
    ))
    replay(test_data, [float(row["refined_iou"]) for row in saved],
           [[float(row[key]) for key in COORDINATES] for row in saved])
    best, gains = best_challengers(scorer, test_data)
    write_results(root, rows, test_data, select(best, gains, SWITCH_THRESHOLDS[compared]), report)
