"""Train a meta-ranker combining all Track A scores, geometry, and appearance verifier."""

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
from xgboost import XGBRegressor

from .compare_track_a_boosted_rerank import load_detector
from .compare_track_a_combined_proposals import proposal_features
from .compare_track_a_direct_rectangles import refinement_paths
from .compare_track_a_edge_refinement import EDGES, digest, truth_corners
from .compare_track_a_final_crop_blend import load_edges
from .compare_track_a_full_combined import training_plan
from .compare_track_a_hand_appearance import FEATURES, TOP_K, crop_features
from .compare_track_a_refined_crops import read_arrays
from .compare_track_a_rerankers import mean_gain_interval
from .compare_track_a_vote_fusion import fuse_candidate, paired_threshold, vote_scores
from .refine_track_a_boxes import ious_for_boxes
from .rerank_track_a_rectangles import load_predictions
from .track_a_direct_rectangles import FineChannelMap
from .track_a_foreground_map import proposal_foreground
from .track_a_full_combined_finish import COORDINATES, WEIGHT_GRID
from .track_a_selection_trials import distinct_seed_voters, photo_support
from .train_track_a import image_path
from .train_track_a_full import SEED, SHARD_PHOTOS, feature_shards, save_json, save_model


TRAIN_PHOTOS = 3000
VERIFIER_TRAIN_PHOTOS = 10000
VERIFIER_WEIGHT = 4.0
META_WEIGHTS = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0)


def build_meta_features(refined, vectors, seeds, hog_count, binary, context, cue, verify,
                        crop_weight, foreground_weight, vote_weight, verifier_weight):
    """Build per-candidate tabular meta-features combining all scores, geometry, and cluster support."""
    n = len(refined)
    left, top, right, bottom = refined.T
    width = np.maximum(right - left, 1e-6)
    height = np.maximum(bottom - top, 1e-6)
    area = width * height
    aspect = width / height
    is_direct = np.zeros(n, dtype=np.float32)
    is_direct[hog_count:] = 1.0
    margin = vectors[:, -8]

    combined = binary + crop_weight * context + foreground_weight * cue + verifier_weight * verify
    order = np.argsort(-combined, kind="stable")
    support = photo_support(refined, seeds, order)
    voters = distinct_seed_voters(seeds, order)

    # Agreement with top-10 candidates from distinct seeds
    top_voters = voters[:10]
    if len(top_voters):
        ious_to_top = np.stack([ious_for_boxes(refined, refined[v]) for v in top_voters], axis=1)
        diff_seed = seeds[:, None] != seeds[top_voters][None, :]
        masked_ious = np.where(diff_seed, ious_to_top, 0.0)
        max_neighbor_iou = masked_ious.max(axis=1)
        neighbor_count_50 = (masked_ious >= 0.5).sum(axis=1).astype(np.float32)
    else:
        max_neighbor_iou = np.zeros(n, dtype=np.float32)
        neighbor_count_50 = np.zeros(n, dtype=np.float32)

    # Within-photo relative scores (centered and scaled)
    def zscore(x):
        std = float(np.std(x))
        return (x - float(np.mean(x))) / (std if std > 1e-6 else 1.0)

    ranks_combined = (np.argsort(order) + 1).astype(np.float32) / max(n, 1)

    return np.column_stack((
        binary,
        context,
        cue,
        verify,
        combined,
        support,
        combined + vote_weight * support,
        margin,
        is_direct,
        left,
        top,
        right,
        bottom,
        width,
        height,
        area,
        aspect,
        max_neighbor_iou,
        neighbor_count_50,
        ranks_combined,
        zscore(verify),
        zscore(context),
        zscore(binary),
        zscore(cue),
    )).astype(np.float32), combined, support, voters


def training_batch(photos, settings, colour, selectors, blend, vote_weight, verifier_weight, verifier,
                   detectors, refiners, folds, _start, rows):
    features, targets, weights, photo_ids = [], [], [], []
    classifier, scorer, foreground = selectors
    crop_weight, foreground_weight = blend
    for idx, row in enumerate(rows):
        fold = folds[row.user_id]
        with Image.open(image_path(photos, row)) as photo:
            prepared = proposal_features(
                photo, *detectors[fold], settings, colour, refiners[fold], direct_channel_map=FineChannelMap,
            )
            if prepared is None:
                continue
            _, refined, raw, crops, vectors, seeds, hog_count = prepared
            cue = proposal_foreground(photo, refined, foreground)
            verify = np.clip(verifier.predict(crop_features(photo.convert("RGB"), refined)), 0, 1)
        binary = classifier.predict_proba(raw)[:, 1]
        context = np.clip(scorer.predict(crops), 0, 1)
        meta_x, _, _, _ = build_meta_features(
            refined, vectors, seeds, hog_count, binary, context, cue, verify,
            crop_weight, foreground_weight, vote_weight, verifier_weight,
        )
        truth = truth_corners(np.asarray(row.box))
        ious = ious_for_boxes(refined, truth)
        features.append(meta_x)
        targets.append(ious)
        weights.append(np.full(len(ious), 1.0 / len(ious), dtype=np.float32))
        photo_ids.append(np.full(len(ious), idx, dtype=np.int32))
    n_cols = 24
    return {
        "features": np.concatenate(features) if features else np.empty((0, n_cols), dtype=np.float32),
        "ious": np.concatenate(targets) if targets else np.empty(0, dtype=np.float32),
        "weights": np.concatenate(weights) if weights else np.empty(0, dtype=np.float32),
        "photos": np.asarray([len(features)]),
    }


def fit_meta_ranker(root, files, workers):
    path = root / "meta_ranker.joblib"
    ious = read_arrays(files, "ious")
    if path.is_file():
        return joblib.load(path), ious
    print(f"Fitting meta-ranker on {len(ious):,} candidates.", flush=True)
    features = read_arrays(files, "features")
    weights = read_arrays(files, "weights")
    model = XGBRegressor(
        objective="reg:squarederror", tree_method="hist", max_bin=256, max_depth=6,
        n_estimators=400, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
        n_jobs=workers, random_state=SEED,
    )
    model.fit(features, ious, sample_weight=weights / weights.mean())
    save_model(path, model)
    return model, ious


def candidate_scores(photo, settings, colour, selectors, blend, vote_weight, verifier_weight,
                     verifier, meta_ranker, detectors, refiner):
    prepared = proposal_features(photo, *detectors, settings, colour, refiner, direct_channel_map=FineChannelMap)
    if prepared is None:
        return None
    _, refined, raw, crops, vectors, seeds, hog_count = prepared
    classifier, scorer, foreground = selectors
    cue = proposal_foreground(photo, refined, foreground)
    verify = np.clip(verifier.predict(crop_features(photo.convert("RGB"), refined)), 0, 1)
    binary = classifier.predict_proba(raw)[:, 1]
    context = np.clip(scorer.predict(crops), 0, 1)
    meta_x, combined, support, voters = build_meta_features(
        refined, vectors, seeds, hog_count, binary, context, cue, verify, *blend, vote_weight, verifier_weight,
    )
    return refined, seeds, hog_count, meta_x, combined + vote_weight * support, voters, np.clip(
        meta_ranker.predict(meta_x), 0, 1,
    )


def score_batch(photos, settings, colour, selectors, blend, fusion, vote_weight, verifier_weight, verifier, meta_ranker,
                detectors, refiners, folds, weights, _start, rows, *, fusion_grid=None):
    if fusion_grid is not None and len(weights) != 1:
        raise ValueError("Fusion tuning requires one frozen meta-ranker weight.")
    columns = len(fusion_grid) if fusion_grid is not None else len(weights)
    scores = np.zeros((len(rows), columns))
    boxes = np.zeros((len(rows), columns, 4))
    ranks = np.zeros((len(rows), columns), dtype=np.int16)
    counts = np.zeros((len(rows), 2), dtype=np.int16)
    coverage = np.zeros((len(rows), len(TOP_K)))
    for i, row in enumerate(rows):
        fold = folds[row.user_id] if folds is not None else 0
        with Image.open(image_path(photos, row)) as photo:
            selection = candidate_scores(
                photo, settings, colour, selectors, blend, vote_weight, verifier_weight,
                verifier, meta_ranker, detectors[fold], refiners[fold],
            )
        if selection is None:
            continue
        refined, seeds, hog_count, _, base_unified, u_voters, meta_pred = selection
        order = np.argsort(-base_unified, kind="stable")
        positions = np.argsort(order) + 1
        truth = truth_corners(np.asarray(row.box))
        overlaps = ious_for_boxes(refined, truth)[order]
        coverage[i] = [overlaps[:k].max() for k in TOP_K]
        counts[i] = hog_count, len(refined) - hog_count

        for col, weight in enumerate(weights):
            if weight == 0.0:
                winner, voters = int(np.argmax(base_unified)), u_voters
            else:
                blended = base_unified + weight * meta_pred
                m_order = np.argsort(-blended, kind="stable")
                voters = distinct_seed_voters(seeds, m_order)
                winner = int(np.argmax(blended))
            destination = slice(None) if fusion_grid is not None else slice(col, col + 1)
            fused = fuse_candidate(refined, seeds, voters, winner, fusion_grid or (fusion,))
            ranks[i, destination] = positions[winner]
            boxes[i, destination] = fused
            scores[i, destination] = ious_for_boxes(fused, truth)
    return {"scores": scores, "boxes": boxes, "ranks": ranks, "counts": counts, "coverage": coverage}


def replay_fusion(files, original, column):
    for key in ("scores", "boxes", "ranks"):
        np.testing.assert_allclose(read_arrays(files, key)[:, 0], read_arrays(original, key)[:, column], atol=1e-12)
    for key in ("counts", "coverage"):
        np.testing.assert_array_equal(read_arrays(files, key), read_arrays(original, key))


def tune_fusion(root, tuning, test, selectors, scorer, blend, fusion, vote, verifier_weight, verifier, detectors,
                refiners, folds, final_detector, final_refiner, model_inputs, workers):
    source = root
    root = source / "fusion_tuning"
    root.mkdir(exist_ok=True)
    saved_weights = json.loads((source / "tuning_metrics.json").read_text())
    tune_weight, test_weight = saved_weights["selected_weight"], saved_weights["tested_weight"]
    if tune_weight != test_weight:
        raise ValueError("The saved tuning and test meta-ranker weights differ.")
    meta_ranker = joblib.load(source / "meta_ranker.joblib")
    settings = (fusion, (0.0, 0.0)) + tuple(
        (overlap, movement)
        for overlap in (0.40, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85)
        for movement in (0.25, 0.50, 0.75, 1.0)
        if (overlap, movement) != fusion
    )
    sources = [source / name for name in ("run.json", "tuning_metrics.json", "predictions.csv", "meta_ranker.joblib")]
    anchors = {
        "schema": 1, "settings": [list(pair) for pair in settings],
        "input_sha256": [digest(path) for path in (*sources, *model_inputs)],
    }
    manifest = root / "run.json"
    if manifest.exists() and json.loads(manifest.read_text()) != anchors:
        raise ValueError("The fusion checkpoints use different inputs.")
    save_json(manifest, anchors)

    def score_split(split, rows, selector, model_detectors, model_refiners, fold_by_user, grid):
        files = feature_shards(root, split, rows, workers, partial(
            scorer, selector, blend, fusion, vote, verifier_weight, verifier, meta_ranker,
            model_detectors, model_refiners, fold_by_user, (tune_weight,), fusion_grid=grid,
        ))
        return files, [source / split / path.name for path in files]

    files, original = score_split("tuning", tuning, selectors[0], detectors, refiners, folds, settings)
    replay_fusion(files, original, META_WEIGHTS.index(tune_weight))
    tuning_scores = read_arrays(files, "scores").mean(axis=0)
    chosen = int(tuning_scores.argmax())
    selected = settings[chosen]
    report = {
        "tuning_photos": len(tuning), "meta_weight": tune_weight,
        "reference_setting": fusion, "selected_setting": selected,
        "tuning_reference_mean_iou": float(tuning_scores[0]),
        "tuning_selected_mean_iou": float(tuning_scores[chosen]),
        "tuning_no_fusion_mean_iou": float(tuning_scores[1]),
        "tuning_grid": [
            {"minimum_neighbor_iou": overlap, "movement_fraction": movement, "mean_iou": mean}
            for (overlap, movement), mean in zip(settings, tuning_scores.tolist(), strict=True)
        ],
    }
    save_json(root / "tuning_metrics.json", report)
    print(f"Fusion tuning: {tuning_scores[0]:.4f} → {tuning_scores[chosen]:.4f}; selected {selected}.", flush=True)

    files, original = score_split("test", test, selectors[1], (final_detector,), (final_refiner,), None, (fusion, selected))
    replay_fusion(files, original, 1)
    before, after = read_arrays(files, "scores").T
    ranks = read_arrays(files, "ranks")
    np.testing.assert_array_equal(ranks[:, 0], ranks[:, 1])
    boxes = read_arrays(files, "boxes")
    counts = read_arrays(files, "counts")
    previous = load_predictions(source / "predictions.csv")
    if [(row.image_id, row.user_id) for row in test] != [(row["image_id"], row["user_id"]) for row in previous]:
        raise ValueError("The test identities differ from the saved meta-ranker run.")
    np.testing.assert_allclose(before, [float(row["meta_iou"]) for row in previous], rtol=0, atol=1e-12)
    report |= {
        "test_photos": len(test), "reference_mean_iou": float(before.mean()), "tuned_mean_iou": float(after.mean()),
        "mean_iou_gain_ci_95_by_user": mean_gain_interval(after - before, [row.user_id for row in test], SEED),
        "iou_at_least_0_5": paired_threshold(before, after, 0.5, label="tuned"),
        "iou_at_least_0_75": paired_threshold(before, after, 0.75, label="tuned"),
        "moved_boxes": int(np.any(boxes[:, 0] != boxes[:, 1], axis=1).sum()),
        "max_refined_proposals": int(counts.sum(axis=1).max()),
    }
    if report["max_refined_proposals"] > TOP_K[-1]:
        raise ValueError("The fixed proposal budget was exceeded.")
    output = root / "predictions.csv"
    temp = output.with_suffix(".csv.tmp")
    with temp.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("image_id", "user_id", "reference_iou", "tuned_iou", *COORDINATES))
        writer.writerows((row.image_id, row.user_id, a, b, *box)
                         for row, a, b, box in zip(test, before, after, boxes[:, 1], strict=True))
    temp.replace(output)
    save_json(root / "metrics.json", report)
    print(json.dumps({key: value for key, value in report.items() if key != "tuning_grid"}, indent=2), flush=True)


def run(args):
    art, root = args.artifacts, args.output_dir
    old, hog, _, clean, _, tuning, test, folds = training_plan(args.data_dir, art)
    combined = art / "track_a_fine_combined"
    fine = art / "track_a_fine_detector"
    coarse = art / "track_a_full_combined"
    verifier_dir = args.verifier_dir or (art / "track_a_hand_appearance_10k_1200")

    # Exclude the photos used to train the appearance verifier so meta-training has zero leakage.
    verifier_photos = {row.image_id for row in Random(SEED).sample(clean, args.verifier_photos)}
    remaining = [row for row in clean if row.image_id not in verifier_photos]
    training = Random(SEED + 1).sample(remaining, args.train_photos)

    previous = load_predictions(verifier_dir / "predictions.csv")
    by_id = {row.image_id: row for row in test}
    test = [by_id[row["image_id"]] for row in previous]

    tuned = json.loads((combined / "tuning_metrics.json").read_text())
    blend = tuned["selected_crop_weight"], tuned["selected_foreground_weight"]
    frozen_path = old / "vote_fusion/metrics.json"
    frozen = json.loads(frozen_path.read_text())
    fusion = frozen["minimum_neighbor_iou"], frozen["movement_fraction"]
    vote = frozen["geometric_vote_weight"]
    full_path = art / "track_a_full/model.joblib"
    first, second, third, edges = refinement_paths(art)
    detector_folds = [
        (hog / f"boosted_fold_{i + 1}.ubj", fine / f"larger_bank_{i + 1}.ubj") for i in range(3)
    ]
    detector_pair = hog / "boosted_detector.ubj", combined / "fine_detector.ubj"
    selector_paths = [
        (combined / name / "ranker.joblib", combined / name / "final_crop.joblib",
         coarse / name / "foreground.joblib")
        for name in ("tuning_models", "final_models")
    ]

    manifest = root / "run.json"
    config = {"schema": 1, "training_photos": args.train_photos, "verifier_photos": args.verifier_photos,
              "verifier_weight": args.verifier_weight, "weights": list(META_WEIGHTS)}
    if manifest.is_file() and json.loads(manifest.read_text()) != config:
        raise ValueError("Existing checkpoints use different settings.")
    if args.tune_fusion and not manifest.is_file():
        raise ValueError("Fusion tuning requires a completed meta-ranker run.")
    if not args.tune_fusion:
        save_json(manifest, config)

    baseline = joblib.load(full_path)
    photos = args.data_dir / "photos/train"
    settings, colour = baseline["settings"], baseline["colour"]
    fold_detectors = tuple(tuple(map(load_detector, pair)) for pair in detector_folds)
    fold_refiners = tuple((joblib.load(path), (load_edges(second[i]), load_edges(third[i])))
                          for i, path in enumerate(first))
    verifier = joblib.load(verifier_dir / "verifier.joblib")
    tune_selector = tuple(map(joblib.load, selector_paths[0]))
    final_selector = tuple(map(joblib.load, selector_paths[1]))


    if args.tune_fusion:
        model_inputs = [
            args.data_dir / "train.csv", full_path, frozen_path, combined / "tuning_metrics.json",
            verifier_dir / "verifier.joblib", *first, *detector_pair,
            *(path for pair in (*detector_folds, *selector_paths) for path in pair),
            *(directory / f"{edge}.joblib" for directory in (*second, *third, *edges) for edge in EDGES),
        ]
        final_detector = tuple(map(load_detector, detector_pair))
        final_refiner = baseline["refiners"], tuple(map(load_edges, edges))
        tune_fusion(
            root, tuning, test, (tune_selector, final_selector), partial(score_batch, photos, settings, colour),
            blend, fusion, vote, args.verifier_weight, verifier, fold_detectors, fold_refiners, folds,
            final_detector, final_refiner, model_inputs, args.workers,
        )
        return

    train_files = feature_shards(root, "training", training, args.workers, partial(
        training_batch, photos, settings, colour, tune_selector, blend, vote, args.verifier_weight, verifier,
        fold_detectors, fold_refiners, folds,
    ))
    meta_ranker, ious = fit_meta_ranker(root, train_files, args.workers)
    training_metrics = {
        "training_photos": int(read_arrays(train_files, "photos").sum()),
        "training_candidates": len(ious),
        "meta_features": 24,
    }

    tune_files = feature_shards(root, "tuning", tuning, args.workers, partial(
        score_batch, photos, settings, colour, tune_selector, blend, fusion, vote, args.verifier_weight, verifier, meta_ranker,
        fold_detectors, fold_refiners, folds, META_WEIGHTS,
    ))
    tune_scores = read_arrays(tune_files, "scores").mean(axis=0)
    chosen = int(tune_scores.argmax())
    test_idx = chosen or (1 + int(tune_scores[1:].argmax()))
    tune_report = training_metrics | {
        "tuning_photos": len(tuning),
        "tuning_weights": dict(zip(META_WEIGHTS, tune_scores.tolist(), strict=True)),
        "selected_weight": META_WEIGHTS[chosen],
        "tested_weight": META_WEIGHTS[test_idx],
    }
    save_json(root / "tuning_metrics.json", tune_report)
    print(json.dumps(tune_report, indent=2), flush=True)

    final_detector = tuple(map(load_detector, detector_pair))
    final_refiner = baseline["refiners"], tuple(map(load_edges, edges))
    test_files = feature_shards(root, "test", test, args.workers, partial(
        score_batch, photos, settings, colour, final_selector, blend, fusion, vote, args.verifier_weight, verifier, meta_ranker,
        (final_detector,), (final_refiner,), None, (0.0, tune_report["tested_weight"]),
    ))
    before, after = read_arrays(test_files, "scores").T
    np.testing.assert_allclose(before, [float(row["verifier_iou"]) for row in previous], atol=1e-12)
    delta = after - before
    out_boxes = read_arrays(test_files, "boxes")[:, 1]
    ranks = read_arrays(test_files, "ranks")[:, 1]
    deep = ranks > 20
    metrics = tune_report | {
        "test_photos": len(test),
        "baseline_mean_iou": float(before.mean()),
        "meta_mean_iou": float(after.mean()),
        "mean_iou_gain_ci_95_by_user": mean_gain_interval(delta, [row.user_id for row in test], SEED),
        "iou_at_least_0_5": paired_threshold(before, after, 0.5, label="meta"),
        "iou_at_least_0_75": paired_threshold(before, after, 0.75, label="meta"),
        "changed_winners": int((ranks > 1).sum()),
        "deep_picks": {
            "count": int(deep.sum()),
            "improved": int((deep & (delta > 1e-12)).sum()),
            "worsened": int((deep & (delta < -1e-12)).sum()),
        },
    }
    save_json(root / "metrics.json", metrics)
    print(json.dumps(metrics, indent=2), flush=True)

    output = root / "predictions.csv"
    temp = output.with_suffix(".csv.tmp")
    with temp.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("image_id", "user_id", "baseline_iou", "meta_iou", "baseline_rank", *COORDINATES))
        writer.writerows(
            (row.image_id, row.user_id, a, b, rank, *box)
            for row, a, b, rank, box in zip(test, before, after, ranks, out_boxes, strict=True)
        )
    temp.replace(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    parser.add_argument("--data-dir", type=Path, default=Path("dataset/track_a_data"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/track_a_meta_ranker"))
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--verifier-dir", type=Path)
    parser.add_argument("--verifier-photos", type=int, default=VERIFIER_TRAIN_PHOTOS)
    parser.add_argument("--verifier-weight", type=float, default=VERIFIER_WEIGHT)
    parser.add_argument("--train-photos", type=int, default=TRAIN_PHOTOS)
    parser.add_argument("--tune-fusion", action="store_true", help="Tune box fusion for a completed meta-ranker run.")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args)


if __name__ == "__main__":
    main()
