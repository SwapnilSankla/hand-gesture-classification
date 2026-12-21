"""Test Track B's crop representation as a verifier for the fixed Track A shortlist."""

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

from .classification import pixel_hog64_features
from .compare_track_a_boosted_rerank import load_detector
from .compare_track_a_combined_proposals import combined_windows, proposal_features
from .compare_track_a_direct_rectangles import before_last_refiner, refinement_paths
from .compare_track_a_edge_refinement import EDGES, apply_edge_pass, digest, truth_corners
from .compare_track_a_final_crop_blend import WEIGHTS, load_edges
from .compare_track_a_full_combined import training_plan
from .compare_track_a_refined_crops import read_arrays
from .compare_track_a_rerankers import mean_gain_interval
from .compare_track_a_vote_fusion import fuse_candidate, paired_threshold, vote_scores
from .data import normalized_box_to_pixels
from .refine_track_a_boxes import ious_for_boxes
from .rerank_track_a_rectangles import load_predictions
from .track_a_direct_rectangles import FineChannelMap
from .track_a_foreground_map import proposal_foreground
from .track_a_full_combined_finish import COORDINATES, WEIGHT_GRID
from .track_a_selection_trials import distinct_seed_voters, photo_support
from .train_track_a import image_path
from .train_track_a_full import SEED, SHARD_PHOTOS, feature_shards, save_json, save_model


TRAIN_PHOTOS = 3000
TOP_K = (5, 20, 50, 150)
FEATURES = 28**2 + 7**2 * 36
# Keep the most confident boxes in each band and sample from deeper in that band.
IOU_BANDS = (0.0, 0.10, 0.50, 0.75, np.inf)


def crop_features(photo, boxes):
    rows = np.empty((len(boxes), FEATURES), dtype=np.float32)
    for i, (left, top, right, bottom) in enumerate(boxes):
        bounds = normalized_box_to_pixels((left, top, right - left, bottom - top), photo.size)
        rows[i] = pixel_hog64_features(photo.crop(bounds))
    return rows


def training_batch(photos, settings, colour, detectors, refiners, folds, start, rows):
    features, targets, weights = [], [], []
    for i, row in enumerate(rows, start=start):
        fold = folds[row.user_id]
        with Image.open(image_path(photos, row)) as opened:
            photo = opened.convert("RGB")
            windows = combined_windows(photo, *detectors[fold], settings, direct_channel_map=FineChannelMap)
            if windows is None:
                continue
            raw, vectors, _, hog_count = windows
            intermediate, appearance = before_last_refiner(photo, raw, vectors, colour, refiners[fold])
            boxes = apply_edge_pass(intermediate, appearance, refiners[fold][1][-1])
            ious = ious_for_boxes(boxes, truth_corners(np.asarray(row.box)))
            rng = np.random.default_rng(SEED + i)
            keep = []
            for start_source, end_source in ((0, hog_count), (hog_count, len(boxes))):
                indices = np.arange(start_source, end_source)
                order = indices[np.argsort(vectors[indices, -6], kind="stable")]
                for low, high in zip(IOU_BANDS[:-1], IOU_BANDS[1:], strict=True):
                    band = order[(ious[order] >= low) & (ious[order] < high)]
                    keep.extend(band[:2])
                    keep.extend(rng.choice(band[2:], min(2, max(0, len(band) - 2)), replace=False))
            features.append(crop_features(photo, boxes[keep]))
            targets.append(ious[keep])
            weights.append(np.full(len(keep), 1 / len(keep)))
    return {
        "features": np.concatenate(features) if features else np.empty((0, FEATURES), dtype=np.float32),
        "ious": np.concatenate(targets) if targets else np.empty(0),
        "weights": np.concatenate(weights) if weights else np.empty(0),
        "photos": np.asarray([len(features)]),
    }


def fit_verifier(root, files, workers, *, n_estimators=160, max_depth=5, learning_rate=0.075, subsample=1.0):
    path = root / "verifier.joblib"
    ious = read_arrays(files, "ious")
    if path.is_file():
        return joblib.load(path), ious
    print(f"Fitting the verifier on {len(ious):,} crops.", flush=True)
    features = read_arrays(files, "features")
    weights = read_arrays(files, "weights")
    model = XGBRegressor(
        objective="reg:squarederror", tree_method="hist", max_bin=64, max_depth=max_depth,
        n_estimators=n_estimators, learning_rate=learning_rate, subsample=subsample,
        colsample_bytree=0.45, n_jobs=workers, random_state=SEED,
    )
    model.fit(features, ious, sample_weight=weights / weights.mean())
    save_model(path, model)
    return model, ious


def score_batch(photos, settings, colour, selectors, blend, fusion, vote_weight, verifier,
                detectors, refiners, folds, weights, unified_voting, _start, rows):
    scores = np.zeros((len(rows), len(weights)))
    boxes = np.zeros((len(rows), len(weights), 4))
    ranks = np.zeros((len(rows), len(weights)), dtype=np.int16)
    counts = np.zeros((len(rows), 2), dtype=np.int16)
    coverage = np.zeros((len(rows), len(TOP_K)))
    classifier, scorer, foreground = selectors
    crop_weight, foreground_weight = blend
    for i, row in enumerate(rows):
        fold = folds[row.user_id] if folds is not None else 0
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
        candidates = np.column_stack((refined, vectors[:, -8], seeds, binary, context))
        votes, voters = vote_scores(candidates, crop_weight, vote_weight)
        baseline = votes + foreground_weight * cue
        order = np.argsort(-baseline, kind="stable")
        positions = np.argsort(order) + 1
        truth = truth_corners(np.asarray(row.box))
        overlaps = ious_for_boxes(refined, truth)[order]
        coverage[i] = [overlaps[:k].max() for k in TOP_K]
        counts[i] = hog_count, len(refined) - hog_count
        if not unified_voting:
            winners = np.argmax(baseline[:, None] + verify[:, None] * np.asarray(weights), axis=0)
            ranks[i] = positions[winners]
            for winner in np.unique(winners):
                fused = fuse_candidate(refined, seeds, voters, winner, (fusion,))[0]
                boxes[i, winners == winner] = fused
                scores[i, winners == winner] = ious_for_boxes(fused[None, :], truth)[0]
        else:
            for col, weight in enumerate(weights):
                if weight == 0.0:
                    winner = int(np.argmax(baseline))
                    fused = fuse_candidate(refined, seeds, voters, winner, (fusion,))[0]
                else:
                    combined = binary + crop_weight * context + foreground_weight * cue + weight * verify
                    u_order = np.argsort(-combined, kind="stable")
                    u_voters = distinct_seed_voters(seeds, u_order)
                    u_scores = combined + vote_weight * photo_support(refined, seeds, u_order)
                    winner = int(np.argmax(u_scores))
                    fused = fuse_candidate(refined, seeds, u_voters, winner, (fusion,))[0]
                ranks[i, col] = positions[winner]
                boxes[i, col] = fused
                scores[i, col] = ious_for_boxes(fused[None, :], truth)[0]
    return {"scores": scores, "boxes": boxes, "ranks": ranks, "counts": counts, "coverage": coverage}


def replay(files, original, column):
    np.testing.assert_allclose(read_arrays(files, "scores")[:, 0], read_arrays(original, "scores")[:, column], atol=1e-12)
    np.testing.assert_allclose(read_arrays(files, "boxes")[:, 0], read_arrays(original, "boxes")[:, column], atol=1e-12)
    np.testing.assert_allclose(read_arrays(files, "coverage")[:, -1], read_arrays(original, "best"), atol=1e-12)
    np.testing.assert_array_equal(read_arrays(files, "counts"), read_arrays(original, "counts"))


def tuning_report(root, files, training):
    scores = read_arrays(files, "scores").mean(axis=0)
    coverage = read_arrays(files, "coverage")
    chosen = int(scores.argmax())
    # Always test the best nonzero setting alongside baseline. Mark it as diagnostic if zero won tuning.
    test = chosen or (1 + int(scores[1:].argmax()))
    report = training | {
        "tuning_photos": len(coverage),
        "tuning_coverage": {
            k: {"best_mean_iou": float(col.mean()), "share_at_0_5": float((col >= 0.5).mean()),
                "share_at_0_75": float((col >= 0.75).mean())}
            for k, col in zip(TOP_K, coverage.T, strict=True)
        },
        "tuning_weights": dict(zip(WEIGHTS, scores.tolist(), strict=True)),
        "selected_weight": WEIGHTS[chosen], "tested_weight": WEIGHTS[test],
    }
    save_json(root / "tuning_metrics.json", report)
    print(json.dumps(report, indent=2), flush=True)
    return report


def write_test(root, rows, files, report):
    before, after = read_arrays(files, "scores").T
    boxes = read_arrays(files, "boxes")[:, 1]
    ranks = read_arrays(files, "ranks")[:, 1]
    counts = read_arrays(files, "counts")
    delta = after - before
    deep = ranks > 20
    np.testing.assert_array_less(counts.sum(axis=1), TOP_K[-1] + 1)
    output = root / "predictions.csv"
    temp = output.with_suffix(".csv.tmp")
    with temp.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("image_id", "user_id", "baseline_iou", "verifier_iou", "baseline_rank",
                         "hog_proposals", "direct_proposals", *COORDINATES))
        writer.writerows(
            (row.image_id, row.user_id, a, b, rank, *count, *box)
            for row, a, b, rank, count, box in zip(rows, before, after, ranks, counts, boxes, strict=True)
        )
    temp.replace(output)
    metrics = report | {
        "test_photos": len(rows), "baseline_mean_iou": float(before.mean()), "verifier_mean_iou": float(after.mean()),
        "mean_iou_gain_ci_95_by_user": mean_gain_interval(delta, [row.user_id for row in rows], SEED),
        "iou_at_least_0_5": paired_threshold(before, after, 0.5, label="verifier"),
        "iou_at_least_0_75": paired_threshold(before, after, 0.75, label="verifier"),
        "changed_winners": int((ranks > 1).sum()),
        "deep_picks": {
            "count": int(deep.sum()), "improved": int((deep & (delta > 1e-12)).sum()),
            "worsened": int((deep & (delta < -1e-12)).sum()),
        },
        "max_refined_proposals": int(counts.sum(axis=1).max()),
    }
    save_json(root / "metrics.json", metrics)
    print(json.dumps(metrics, indent=2), flush=True)


def run(args):
    art, root = args.artifacts, args.output_dir
    old, hog, _, clean, _, tuning, test, folds = training_plan(args.data_dir, art)
    combined = art / "track_a_fine_combined"
    fine = art / "track_a_fine_detector"
    coarse = art / "track_a_full_combined"
    training = Random(SEED).sample(clean, args.train_photos)
    previous = load_predictions(combined / "predictions.csv")
    by_id = {row.image_id: row for row in test}
    test = [by_id[row["image_id"]] for row in previous]
    if len(tuning) != 1000 or len(test) != 2000 or len({row.image_id for row in test}) != len(test):
        raise ValueError("The experiment requires the original 1,000 tuning and 2,000 test photos.")
    if [row.user_id for row in test] != [row["user_id"] for row in previous]:
        raise ValueError("The saved test photo users differ from the annotation split.")
    users = [{row.user_id for row in part} for part in (training, tuning, test)]
    if any(users[i] & users[j] for i, j in ((0, 1), (0, 2), (1, 2))):
        raise ValueError("Training, tuning and test users must be disjoint.")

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
    sources = [
        args.data_dir / "train.csv", combined / "run.json", combined / "tuning_metrics.json",
        combined / "predictions.csv", full_path, frozen_path, *first, *detector_pair,
        *(path for pair in (*detector_folds, *selector_paths) for path in pair),
        *(directory / f"{edge}.joblib" for directory in (*second, *third, *edges) for edge in EDGES),
    ]
    manifest = root / "run.json"
    config = {"schema": 1, "training_photos": args.train_photos, "weights": list(WEIGHTS),
              "n_estimators": args.n_estimators, "max_depth": args.max_depth,
              "learning_rate": args.learning_rate, "subsample": args.subsample,
              "unified_voting": args.unified_voting,
              "source_sha256": [digest(path) for path in sources]}
    if manifest.is_file() and json.loads(manifest.read_text()) != config:
        raise ValueError("The verifier checkpoints use different inputs.")
    save_json(manifest, config)

    baseline = joblib.load(full_path)
    photos = args.data_dir / "photos/train"
    settings, colour = baseline["settings"], baseline["colour"]
    fold_detectors = tuple(tuple(map(load_detector, pair)) for pair in detector_folds)
    fold_refiners = tuple((joblib.load(path), (load_edges(second[i]), load_edges(third[i])))
                          for i, path in enumerate(first))
    if args.reuse_verifier is not None:
        train_files = sorted((args.reuse_verifier / "training").glob("*.npz"))
        if not train_files and args.reuse_training_dir is not None:
            train_files = sorted((args.reuse_training_dir / "training").glob("*.npz"))
        ious = read_arrays(train_files, "ious")
        verifier = joblib.load(args.reuse_verifier / "verifier.joblib")
        print(f"Reusing verifier from {args.reuse_verifier / 'verifier.joblib'}.", flush=True)
    elif args.reuse_training_dir is not None:
        train_files = sorted((args.reuse_training_dir / "training").glob("*.npz"))
        if not train_files:
            raise ValueError(f"No training shards found in {args.reuse_training_dir / 'training'}")
        print(f"Reusing {len(train_files)} training shards from {args.reuse_training_dir}.", flush=True)
        verifier, ious = fit_verifier(
            root, train_files, args.workers,
            n_estimators=args.n_estimators, max_depth=args.max_depth,
            learning_rate=args.learning_rate, subsample=args.subsample,
        )
    else:
        train_files = feature_shards(root, "training", training, args.workers, partial(
            training_batch, photos, settings, colour, fold_detectors, fold_refiners, folds,
        ))
        verifier, ious = fit_verifier(
            root, train_files, args.workers,
            n_estimators=args.n_estimators, max_depth=args.max_depth,
            learning_rate=args.learning_rate, subsample=args.subsample,
        )
    training_metrics = {
        "training_photos": int(read_arrays(train_files, "photos").sum()),
        "training_users": len(users[0]), "training_crops": len(ious), "crop_features": FEATURES,
        "training_crops_by_iou_band": np.histogram(ious, IOU_BANDS)[0].tolist(),
    }
    tune_selector = tuple(map(joblib.load, selector_paths[0]))
    tune_files = feature_shards(root, "tuning", tuning, args.workers, partial(
        score_batch, photos, settings, colour, tune_selector, blend, fusion, vote, verifier,
        fold_detectors, fold_refiners, folds, WEIGHTS, args.unified_voting,
    ))
    original_tune = [combined / "tuning" / path.name for path in tune_files]
    replay(tune_files, original_tune, WEIGHT_GRID.index(blend))
    tuned = tuning_report(root, tune_files, training_metrics)

    final_selector = tuple(map(joblib.load, selector_paths[1]))
    final_detector = tuple(map(load_detector, detector_pair))
    final_refiner = baseline["refiners"], tuple(map(load_edges, edges))
    test_files = feature_shards(root, "test", test, args.workers, partial(
        score_batch, photos, settings, colour, final_selector, blend, fusion, vote, verifier,
        (final_detector,), (final_refiner,), None, (0.0, tuned["tested_weight"]), args.unified_voting,
    ))
    original_test = [combined / "test" / f"{start:06d}.npz" for start in range(0, len(test), SHARD_PHOTOS)]
    replay(test_files, original_test, 0)
    np.testing.assert_allclose(read_arrays(test_files, "scores")[:, 0],
                               [float(row["full_iou"]) for row in previous], atol=1e-12)
    write_test(root, test, test_files, tuned)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    parser.add_argument("--data-dir", type=Path, default=Path("dataset/track_a_data"))
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--train-photos", type=int, default=TRAIN_PHOTOS)
    parser.add_argument("--n-estimators", type=int, default=160)
    parser.add_argument("--max-depth", type=int, default=5)
    parser.add_argument("--learning-rate", type=float, default=0.075)
    parser.add_argument("--subsample", type=float, default=1.0)
    parser.add_argument("--reuse-training-dir", type=Path)
    parser.add_argument("--reuse-verifier", type=Path)
    parser.add_argument("--unified-voting", action="store_true")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.output_dir is None:
        args.output_dir = args.artifacts / "track_a_hand_appearance"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args)


if __name__ == "__main__":
    main()
