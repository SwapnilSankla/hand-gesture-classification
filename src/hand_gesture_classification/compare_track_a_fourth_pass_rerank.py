"""Measure fourth-pass coverage and rerank the top five distinct detector windows."""

import argparse
import csv
import fcntl
import hashlib
import json
from functools import partial
from pathlib import Path
from random import Random

import joblib
import numpy as np
from PIL import Image
from threadpoolctl import threadpool_limits
from xgboost import XGBRegressor

from .compare_track_a_boosted_rerank import load_detector
from .compare_track_a_direct_rectangles import refinement_paths
from .compare_track_a_edge_refinement import EDGES, apply_edge_pass, digest, fit_edge_models, truth_corners
from .compare_track_a_final_crop_blend import load_edges
from .compare_track_a_fifth_pass import PROFILE_WIDTH, edge_profiles
from .compare_track_a_fourth_pass import TRAIN_PHOTOS, WIDTH, features_for_boxes
from .compare_track_a_full_combined import training_plan
from .compare_track_a_meta_ranker import candidate_scores
from .compare_track_a_refined_crops import read_arrays
from .compare_track_a_rerankers import mean_gain_interval
from .compare_track_a_vote_fusion import fuse_candidate, paired_threshold
from .refine_track_a_boxes import TRAIN_MIN_IOU, ious_for_boxes
from .rerank_track_a_rectangles import load_predictions
from .track_a_full_combined_finish import COORDINATES
from .track_a_selection_trials import distinct_seed_voters
from .train_track_a import image_path
from .train_track_a_full import SEED, feature_shards, save_json, save_model


TOP_K = (1, 5, 20)
WEIGHTS = (0.0, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0)
MIN_HEADROOM = 0.01
FEATURE_WIDTH = WIDTH + 24 + 4 + 3
FIFTH_FEATURE_WIDTH = PROFILE_WIDTH + 2 * 24 + 4 + 4


def candidate_batch(photos, settings, colour, selection, fusion, meta_weight, detectors, refiners,
                    edge_models, edge_strength, folds, depth, _start, rows, *, fifth=None):
    limit, width = (min(depth, 5), FEATURE_WIDTH) if fifth is None else (depth, FIFTH_FEATURE_WIDTH)
    overlap = np.full((len(rows), depth), -1.0)
    features = np.zeros((len(rows), limit, width), dtype=np.float32)
    boxes = np.zeros((len(rows), limit, 4))
    baseline = np.zeros((len(rows), limit))
    counts = np.zeros((len(rows), 2), dtype=np.int16)
    for i, row in enumerate(rows):
        fold = folds[row.user_id] if folds is not None else 0
        with Image.open(image_path(photos, row)) as photo:
            prepared = candidate_scores(photo, settings, colour, *selection, detectors[fold], refiners[fold])
            if prepared is None:
                continue
            refined, seeds, hog_count, meta_x, base, _, meta_pred = prepared
            scores = base + meta_weight * meta_pred
            candidates = distinct_seed_voters(seeds, np.argsort(-scores, kind="stable"), limit=depth)
            voters = candidates[:5]
            fused = np.vstack([fuse_candidate(refined, seeds, voters, winner, (fusion,))[0] for winner in candidates])
            corrected = apply_edge_pass(fused, features_for_boxes(photo, fused, colour), edge_models[fold])
            corrected = fused + edge_strength * (corrected - fused)
            keep = candidates[:limit]
            end = len(keep)
            if fifth is None:
                features[i, :end] = np.column_stack((
                    features_for_boxes(photo, corrected[:end], colour), meta_x[keep], corrected[:end] - fused[:end],
                    meta_pred[keep], scores[keep] - scores[keep[0]], np.arange(end),
                ))
            else:
                models, strength = fifth
                profiles = edge_profiles(photo, corrected, colour)
                after = apply_edge_pass(corrected, profiles, models[fold])
                after = corrected + strength * (after - corrected)
                winner = np.broadcast_to(meta_x[keep[0]], (end, meta_x.shape[1]))
                features[i, :end] = np.column_stack((
                    profiles, meta_x[keep], winner, after - corrected, meta_pred[keep],
                    scores[keep] - scores[keep[0]], np.arange(end), ious_for_boxes(after, after[0]),
                ))
                corrected = after
        counts[i] = hog_count, len(refined) - hog_count
        overlap[i, :len(corrected)] = ious_for_boxes(corrected, truth_corners(np.asarray(row.box)))
        boxes[i, :end] = corrected[:end]
        baseline[i, :end] = scores[keep]
    return {"iou": overlap, "features": features, "boxes": boxes, "baseline": baseline, "counts": counts}


def lists(files):
    return {field: read_arrays(files, field) for field in ("iou", "features", "boxes", "baseline", "counts")}


def measure_coverage(data):
    return {
        str(k): {"best_mean_iou": float(best.mean()), "share_at_0_5": float((best >= 0.5).mean()),
                 "share_at_0_75": float((best >= 0.75).mean())}
        for k in TOP_K
        for best in [np.maximum(data["iou"][:, :k].max(axis=1), 0)]
    }


def held_out_edges(root, previous, rows, folds, workers):
    files = sorted((previous / "training").glob("*.npz"))
    eligible = read_arrays(files, "base_iou") >= TRAIN_MIN_IOU
    if len(eligible) != len(rows):
        raise ValueError("The fourth-pass examples differ from the saved training split.")
    groups = np.asarray([folds[row.user_id] for row in rows])[eligible]
    targets = read_arrays(files, "targets")
    with threadpool_limits(limits=workers, user_api="openmp"):
        return tuple(fit_edge_models(root / f"fourth_fold_{fold + 1}", files, targets, groups != fold)
                     for fold in range(3))


def fit_scorer(root, files, workers):
    path = root / "scorer.joblib"
    data = lists(files)
    valid = data["iou"] >= 0
    counts = valid.sum(axis=1, keepdims=True)
    weights = (valid / np.maximum(counts, 1))[valid]
    if path.is_file():
        return joblib.load(path), int(valid.sum())
    model = XGBRegressor(
        objective="reg:squarederror", tree_method="hist", max_bin=64, max_depth=4, n_estimators=300,
        learning_rate=0.05, colsample_bytree=0.45, subsample=0.85, n_jobs=workers, random_state=SEED,
    ).fit(data["features"][valid], data["iou"][valid], sample_weight=weights / weights.mean())
    save_model(path, model)
    return model, int(valid.sum())


def pick(data, scorer, weights):
    features, base = data["features"], data["baseline"]
    valid = (data["boxes"][..., 2:] > data["boxes"][..., :2]).all(axis=2)
    prediction = np.clip(scorer.predict(features.reshape(-1, FEATURE_WIDTH)), 0, 1).reshape(base.shape)
    blended = base[:, :, None] + prediction[:, :, None] * np.asarray(weights)
    blended[~valid] = -np.inf
    positions = blended.argmax(axis=1)
    owners = np.arange(len(base))[:, None]
    return np.maximum(data["iou"][owners, positions], 0), data["boxes"][owners, positions], positions


def replay(data, original_scores, original_boxes):
    np.testing.assert_allclose(np.maximum(data["iou"][:, 0], 0), original_scores, atol=1e-12, rtol=0)
    np.testing.assert_allclose(data["boxes"][:, 0], original_boxes, atol=1e-12, rtol=0)
    if data["counts"].sum(axis=1).max() > 150:
        raise ValueError("The detector exceeded its saved candidate budget.")


def report_test(root, rows, data, scorer, report, selected):
    scores, boxes, picks = pick(data, scorer, (0.0, selected))
    before, after = scores.T
    report |= {
        "test_photos": len(rows), "reference_mean_iou": float(before.mean()), "reranked_mean_iou": float(after.mean()),
        "iou_at_least_0_5": paired_threshold(before, after, 0.5, label="reranked"),
        "iou_at_least_0_75": paired_threshold(before, after, 0.75, label="reranked"),
        "mean_iou_gain_ci_95_by_user": mean_gain_interval(after - before, [row.user_id for row in rows], SEED),
        "changed_winners": int((picks[:, 1] > 0).sum()),
    }
    tmp = root / "predictions.csv.tmp"
    with tmp.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("image_id", "user_id", "reference_iou", "reranked_iou", "chosen_rank", *COORDINATES))
        writer.writerows(
            (row.image_id, row.user_id, a, b, rank + 1, *box)
            for row, a, b, rank, box in zip(rows, before, after, picks[:, 1], boxes[:, 1], strict=True)
        )
    tmp.replace(root / "predictions.csv")
    save_json(root / "metrics.json", report)
    print(json.dumps(report, indent=2), flush=True)


def run(args):
    art, root = args.artifacts, args.output_dir
    old, hog, _, clean, _, tuning, test, folds = training_plan(args.data_dir, art)
    meta = art / "track_a_meta_ranker_25k"
    fourth = art / "track_a_fourth_pass"
    combined, fine = art / "track_a_fine_combined", art / "track_a_fine_detector"
    coarse = art / "track_a_full_combined"
    verifier = art / "track_a_hand_appearance_25k/verifier.joblib"
    full_path = art / "track_a_full/model.joblib"
    fusion_path = old / "vote_fusion/metrics.json"
    meta_config = json.loads((meta / "run.json").read_text())
    meta_weight = json.loads((meta / "tuning_metrics.json").read_text())["selected_weight"]
    fourth_report = json.loads((fourth / "tuning_metrics.json").read_text())
    edge_strength = fourth_report["selected_strength"]
    old_config = json.loads((fourth / "run.json").read_text())
    fusion_info = json.loads(fusion_path.read_text())
    fusion = fusion_info["minimum_neighbor_iou"], fusion_info["movement_fraction"]
    tuned = json.loads((combined / "tuning_metrics.json").read_text())
    blend = tuned["selected_crop_weight"], tuned["selected_foreground_weight"]
    first, second, third, edges = refinement_paths(art)
    detector_folds = [(hog / f"boosted_fold_{i + 1}.ubj", fine / f"larger_bank_{i + 1}.ubj") for i in range(3)]
    final_detector = hog / "boosted_detector.ubj", combined / "fine_detector.ubj"
    selector_paths = [
        (combined / name / "ranker.joblib", combined / name / "final_crop.joblib", coarse / name / "foreground.joblib")
        for name in ("tuning_models", "final_models")
    ]
    support = tuple(fourth / "support_models" / name for name in ("ranker.joblib", "final_crop.joblib", "foreground.joblib"))
    sources = [args.data_dir / "train.csv", verifier, full_path, fusion_path, *first, *final_detector,
               meta / "run.json", meta / "meta_ranker.joblib", meta / "tuning_metrics.json",
               fourth / "run.json", fourth / "tuning_metrics.json", fourth / "predictions.csv",
               combined / "tuning_metrics.json", *support,
               *(path for pair in (*detector_folds, *selector_paths) for path in pair),
               *(path / f"{edge}.joblib" for path in (*second, *third, *edges, fourth / "edge_models") for edge in EDGES)]
    fifth = art / "track_a_fifth_pass"
    if args.fifth_pass:
        sources.extend((fifth / "run.json", fifth / "tuning_metrics.json", fifth / "predictions.csv"))
        sources.extend(fifth / "edge_models" / f"{edge}.joblib" for edge in EDGES)
    manifest = root / "run.json"
    config = {"schema": 1, "depths": list(TOP_K), "weights": list(WEIGHTS), "minimum_headroom": MIN_HEADROOM,
              "source_sha256": [digest(path) for path in sources]}
    if args.fifth_pass:
        config |= {"refinement_pass": 5, "minimum_headroom": MIN_HEADROOM}
    if manifest.exists() and json.loads(manifest.read_text()) != config:
        raise ValueError("Existing proposal caches use different inputs.")
    save_json(manifest, config)

    full = joblib.load(full_path)
    photos = args.data_dir / "photos/train"
    settings, colour = full["settings"], full["colour"]
    selectors = tuple(tuple(map(joblib.load, paths)) for paths in (*selector_paths, support))
    detector_folds = tuple(tuple(map(load_detector, paths)) for paths in detector_folds)
    refiner_folds = tuple((joblib.load(path), (load_edges(second[i]), load_edges(third[i])))
                          for i, path in enumerate(first))
    fourth_edges = load_edges(fourth / "edge_models")
    extra = (blend, fusion_info["geometric_vote_weight"], meta_config["verifier_weight"],
             joblib.load(verifier), joblib.load(meta / "meta_ranker.joblib"))

    def cache(split, rows, selector, detectors, refiners, model_edges, fold_by_user, depth, *, fifth=None):
        return feature_shards(root, split, rows, args.workers, partial(
            candidate_batch, photos, settings, colour, (selector, *extra), fusion, meta_weight,
            detectors, refiners, model_edges, edge_strength, fold_by_user, depth, fifth=fifth,
        ))

    verifier_rows = Random(SEED).sample(clean, meta_config["verifier_photos"])
    verifier_ids = {row.image_id for row in verifier_rows}
    meta_rows = Random(SEED + 1).sample([row for row in clean if row.image_id not in verifier_ids],
                                      meta_config["training_photos"])
    seen = {row.user_id for row in verifier_rows + meta_rows}
    training = Random(SEED + 2).sample([row for row in clean if row.user_id not in seen], TRAIN_PHOTOS)
    id_hash = hashlib.sha256("\n".join(row.image_id for row in training).encode()).hexdigest()
    if id_hash != old_config["training_ids"]:
        raise ValueError("The reconstructed refiner training set does not match the saved examples.")
    if args.fifth_pass:
        from .compare_track_a_fifth_pass_rerank import run_fifth

        run_fifth(args, root, fourth, fifth, training, tuning, test, folds, cache, selectors,
                  detector_folds, refiner_folds, tuple(map(load_detector, final_detector)),
                  (full["refiners"], tuple(map(load_edges, edges))), fourth_edges)
        return

    tuning_data = lists(cache("tuning", tuning, selectors[0], detector_folds, refiner_folds, (fourth_edges,) * 3, folds, 20))
    original = sorted((fourth / "tuning").glob("*.npz"))
    index = old_config["strengths"].index(edge_strength)
    replay(tuning_data, read_arrays(original, "scores")[:, index], read_arrays(original, "boxes")[:, index])
    coverage = measure_coverage(tuning_data)
    report = {"tuning_photos": len(tuning), "tuning_coverage_after_fourth_pass": coverage}
    save_json(root / "coverage.json", report)
    print(json.dumps(report, indent=2), flush=True)
    if coverage["5"]["best_mean_iou"] - coverage["1"]["best_mean_iou"] < MIN_HEADROOM:
        return

    fold_edges = held_out_edges(root, fourth, training, folds, args.workers)
    files = cache("training", training, selectors[2], detector_folds, refiner_folds, fold_edges, folds, 5)
    scorer, training_candidates = fit_scorer(root, files, args.workers)

    scores, _, _ = pick(tuning_data, scorer, WEIGHTS)
    means = scores.mean(axis=0)
    chosen = int(means.argmax())
    compared = chosen or (1 + int(means[1:].argmax()))
    report |= {
        "training_photos": len(training), "training_users": len({row.user_id for row in training}),
        "training_candidates": training_candidates, "selected_weight": WEIGHTS[chosen],
        "compared_weight": WEIGHTS[compared], "tuning_by_weight": dict(zip(WEIGHTS, means.tolist(), strict=True)),
    }
    save_json(root / "tuning_metrics.json", report)
    print(json.dumps(report, indent=2), flush=True)
    saved = load_predictions(fourth / "predictions.csv")
    by_id = {row.image_id: row for row in test}
    rows = [by_id[row["image_id"]] for row in saved]
    if len(rows) != 2000 or len({row.image_id for row in rows}) != 2000 or any(
        row.user_id != previous["user_id"] for row, previous in zip(rows, saved, strict=True)
    ):
        raise ValueError("The test identities differ from the fourth-pass run.")
    test_data = lists(cache(
        "test", rows, selectors[1], (tuple(map(load_detector, final_detector)),),
        ((full["refiners"], tuple(map(load_edges, edges))),), (fourth_edges,), None, 5,
    ))
    replay(test_data, [float(row["refined_iou"]) for row in saved],
           [[float(row[key]) for key in COORDINATES] for row in saved])
    report_test(root, rows, test_data, scorer, report, WEIGHTS[compared])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    parser.add_argument("--data-dir", type=Path, default=Path("dataset/track_a_data"))
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--fifth-pass", action="store_true", help="Measure and rerank fifth-pass candidates.")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.output_dir is None:
        args.output_dir = args.artifacts / ("track_a_fifth_pass_rerank" if args.fifth_pass else "track_a_fourth_pass_rerank")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args)


if __name__ == "__main__":
    main()
