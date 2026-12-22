"""Learn a fourth edge correction on the fixed fused winners of Experiment 7."""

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

from .color_contours import candidate_colour_cues
from .compare_track_a_boosted_rerank import load_detector
from .compare_track_a_direct_rectangles import refinement_paths
from .compare_track_a_edge_refinement import (
    EDGES, MAX_EDGE_SHIFT, apply_edge_pass, digest, edge_scales, fit_edge_models, truth_corners,
)
from .compare_track_a_final_crop_blend import load_edges
from .compare_track_a_foreground import fit_map
from .compare_track_a_full_combined import training_plan
from .compare_track_a_last_refiner import STRENGTHS
from .compare_track_a_meta_ranker import score_batch
from .compare_track_a_refined_crops import read_arrays
from .compare_track_a_rerankers import mean_gain_interval
from .compare_track_a_vote_fusion import paired_threshold
from .refine_track_a_boxes import TRAIN_MIN_IOU, ious_for_boxes
from .rerank_track_a_rectangles import crop_hog, load_predictions
from .track_a_full_combined_finish import COORDINATES, fit_scores
from .train_track_a import image_path
from .train_track_a_full import SEED, SHARD_PHOTOS, feature_shards, save_arrays, save_json


TRAIN_PHOTOS = 3000
SUPPORT_PHOTOS = 16000
WIDTH = 2 * 7 * 7 * 9 + 4 + 2 * 3
CANDIDATE_FIELDS = ("features", "final_crop", "owners", "ious", "targets", "weights", "square")
PATCH_FIELDS = ("features", "labels", "weights")


def filtered_cache(output, source, fields, allowed):
    output.mkdir(exist_ok=True)
    files = []
    for start in range(0, len(allowed), SHARD_PHOTOS):
        path = output / f"{start:06d}.npz"
        files.append(path)
        if path.exists():
            continue
        with np.load(source / path.name) as shard:
            owners = shard["owners"]
            keep = allowed[owners]
            save_arrays(path, **{key: shard[key][keep] for key in fields})
    return files


def features_for_boxes(photo, boxes, colour):
    pad = (boxes[:, 2:] - boxes[:, :2]) * 0.25
    context = np.clip(boxes + np.column_stack((-pad, pad)), 0, 1)
    gray = photo.convert("L")
    cues = candidate_colour_cues(photo, np.concatenate((boxes, context)), colour)
    tight_hog = np.asarray([crop_hog(gray, box) for box in boxes])
    context_hog = np.asarray([crop_hog(gray, box) for box in context])
    return np.column_stack((tight_hog, context_hog, boxes, cues[:len(boxes)], cues[len(boxes):])).astype(np.float32)


def fresh_features(photos, rows, boxes, colour):
    features = np.zeros((len(rows), WIDTH), dtype=np.float32)
    valid = (boxes[:, 2:] > boxes[:, :2]).all(axis=1)
    for index in np.flatnonzero(valid):
        with Image.open(image_path(photos, rows[index])) as photo:
            features[index] = features_for_boxes(photo, boxes[index:index + 1], colour)[0]
    return features


def training_batch(score, photos, colour, start, rows):
    result = score(start, rows)
    scores, boxes = result["scores"][:, 0], result["boxes"][:, 0]
    keep = np.flatnonzero(scores >= TRAIN_MIN_IOU)
    eligible_boxes = boxes[keep]
    chosen = [rows[i] for i in keep]
    truth = truth_corners(np.asarray([row.box for row in chosen], dtype=float).reshape(-1, 4))
    targets = (truth - eligible_boxes) / edge_scales(eligible_boxes)
    return {
        "features": fresh_features(photos, chosen, eligible_boxes, colour),
        "targets": np.clip(targets, -MAX_EDGE_SHIFT, MAX_EDGE_SHIFT), "base_iou": scores,
    }


def evaluate_batch(photos, colour, model, boxes, strengths, start, rows, *, extract=fresh_features):
    before = boxes[start:start + len(rows)]
    truth = truth_corners(np.asarray([row.box for row in rows]))
    after = np.repeat(before[:, None, :], len(strengths), axis=1)
    valid = (before[:, 2:] > before[:, :2]).all(axis=1)
    if valid.any() and any(strengths):
        features = extract(photos, [row for row, keep in zip(rows, valid, strict=True) if keep], before[valid], colour)
        corrected = apply_edge_pass(before[valid], features, model)
        after[valid] += (corrected - before[valid])[:, None, :] * np.asarray(strengths)[None, :, None]
    scores = np.column_stack([ious_for_boxes(after[:, i], truth) for i in range(len(strengths))])
    return {"scores": scores, "boxes": after}


def write_test(root, rows, files, report, expected):
    before, after = read_arrays(files, "scores").T
    np.testing.assert_allclose(before, expected, rtol=0, atol=1e-12)
    boxes = read_arrays(files, "boxes")
    report |= {
        "test_photos": len(rows), "reference_mean_iou": float(before.mean()), "refined_mean_iou": float(after.mean()),
        "mean_iou_gain_ci_95_by_user": mean_gain_interval(after - before, [row.user_id for row in rows], SEED),
        "iou_at_least_0_5": paired_threshold(before, after, 0.5, label="refined"),
        "iou_at_least_0_75": paired_threshold(before, after, 0.75, label="refined"),
        "moved_boxes": int(np.any(boxes[:, 0] != boxes[:, 1], axis=1).sum()),
    }
    temp = root / "predictions.csv.tmp"
    with temp.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("image_id", "user_id", "reference_iou", "refined_iou", *COORDINATES))
        writer.writerows((row.image_id, row.user_id, a, b, *box)
                         for row, a, b, box in zip(rows, before, after, boxes[:, 1], strict=True))
    temp.replace(root / "predictions.csv")
    save_json(root / "metrics.json", report)
    print(json.dumps(report, indent=2), flush=True)


def run(args):
    art, root = args.artifacts, args.output_dir
    old, hog, _, clean, _, tuning, test, folds = training_plan(args.data_dir, art)
    meta = art / "track_a_meta_ranker_25k"
    verifier = art / "track_a_hand_appearance_25k"
    combined = art / "track_a_fine_combined"
    coarse = art / "track_a_full_combined"
    fine = art / "track_a_fine_detector"
    meta_config = json.loads((meta / "run.json").read_text())
    meta_tuning = json.loads((meta / "tuning_metrics.json").read_text())
    verifier_config = json.loads((verifier / "run.json").read_text())
    if verifier_config["training_photos"] != meta_config["verifier_photos"]:
        raise ValueError("The verifier checkpoint differs from the meta-ranker config.")
    meta_weight = meta_tuning["selected_weight"]
    if meta_weight != meta_tuning["tested_weight"]:
        raise ValueError("The saved meta-ranker uses different tuning and test weights.")

    verifier_rows = Random(SEED).sample(clean, meta_config["verifier_photos"])
    verifier_ids = {row.image_id for row in verifier_rows}
    remaining = [row for row in clean if row.image_id not in verifier_ids]
    meta_rows = Random(SEED + 1).sample(remaining, meta_config["training_photos"])
    used_users = {row.user_id for row in verifier_rows + meta_rows}
    eligible = [row for row in clean if row.user_id not in used_users]
    training = Random(SEED + 2).sample(eligible, TRAIN_PHOTOS)
    held_users = {row.user_id for row in training}
    permitted = [i for i, row in enumerate(clean) if row.user_id not in held_users]
    support_ids = Random(SEED + 3).sample(permitted, SUPPORT_PHOTOS)
    support = np.zeros(len(clean), dtype=bool)
    support[support_ids] = True

    frozen_path = old / "vote_fusion/metrics.json"
    frozen = json.loads(frozen_path.read_text())
    fusion = frozen["minimum_neighbor_iou"], frozen["movement_fraction"]
    vote = frozen["geometric_vote_weight"]
    tuned = json.loads((combined / "tuning_metrics.json").read_text())
    blend = tuned["selected_crop_weight"], tuned["selected_foreground_weight"]
    full_model = art / "track_a_full/model.joblib"
    first, second, third, _ = refinement_paths(art)
    detectors = [
        (hog / f"boosted_fold_{i + 1}.ubj", fine / f"larger_bank_{i + 1}.ubj") for i in range(3)
    ]
    sources = [
        args.data_dir / "train.csv", meta / "run.json", meta / "tuning_metrics.json", meta / "predictions.csv",
        meta / "meta_ranker.joblib", verifier / "verifier.joblib", verifier / "run.json", combined / "run.json",
        coarse / "run.json", combined / "tuning_metrics.json", full_model, frozen_path, *first,
        *(path for pair in detectors for path in pair),
        *(directory / f"{edge}.joblib" for directory in (*second, *third) for edge in EDGES),
    ]
    train_ids = "\n".join(row.image_id for row in training)
    config = {"schema": 1, "training_ids": hashlib.sha256(train_ids.encode()).hexdigest(),
              "support_photos": SUPPORT_PHOTOS, "strengths": list(STRENGTHS),
              "source_sha256": [digest(path) for path in sources]}
    manifest = root / "run.json"
    if manifest.exists() and json.loads(manifest.read_text()) != config:
        raise ValueError("The fourth-pass checkpoints use different inputs.")
    save_json(manifest, config)

    print(f"Training supporting scorers on {SUPPORT_PHOTOS:,} photos outside {len(held_users):,} refiner users.", flush=True)
    candidate_files = filtered_cache(root / "support_candidates", combined / "tune_fit_candidates", CANDIDATE_FIELDS, support)
    patch_files = filtered_cache(root / "support_patches", coarse / "tune_fit_patches", PATCH_FIELDS, support)
    support_root = root / "support_models"
    classifier, scorer = fit_scores(support_root, candidate_files, [], np.empty(0), args.workers)
    foreground = fit_map(support_root / "foreground.joblib", patch_files, args.workers)
    photos = args.data_dir / "photos/train"
    full = joblib.load(full_model)
    colour = full["colour"]
    fold_detectors = tuple(tuple(map(load_detector, pair)) for pair in detectors)
    fold_refiners = tuple((joblib.load(path), (load_edges(second[i]), load_edges(third[i])))
                          for i, path in enumerate(first))
    predict = partial(
        score_batch, photos, full["settings"], colour, (classifier, scorer, foreground), blend, fusion, vote,
        meta_config["verifier_weight"], joblib.load(verifier / "verifier.joblib"),
        joblib.load(meta / "meta_ranker.joblib"), fold_detectors, fold_refiners, folds, (meta_weight,),
    )
    train_files = feature_shards(root, "training", training, args.workers, partial(training_batch, predict, photos, colour))
    targets = read_arrays(train_files, "targets")
    if not len(targets):
        raise ValueError("No held-out winning box reached the minimum training IoU.")
    with threadpool_limits(limits=args.workers, user_api="openmp"):
        model = fit_edge_models(root / "edge_models", train_files, targets)

    original_tune = sorted((meta / "tuning").glob("*.npz"))
    meta_col = meta_config["weights"].index(meta_weight)
    tune_boxes = read_arrays(original_tune, "boxes")[:, meta_col]
    tune_files = feature_shards(root, "tuning", tuning, args.workers, partial(
        evaluate_batch, photos, colour, model, tune_boxes, STRENGTHS,
    ))
    scores = read_arrays(tune_files, "scores")
    np.testing.assert_allclose(scores[:, 0], read_arrays(original_tune, "scores")[:, meta_col], rtol=0, atol=1e-12)
    means = scores.mean(axis=0)
    selected = int(means.argmax())
    compared = selected or 1 + int(means[1:].argmax())
    report = {
        "refiner_training_photos": len(training), "refiner_training_users": len(held_users),
        "training_winners": len(targets), "training_winner_mean_iou": float(read_arrays(train_files, "base_iou").mean()),
        "support_photos": SUPPORT_PHOTOS, "tuning_photos": len(tuning), "selected_strength": STRENGTHS[selected],
        "compared_strength": STRENGTHS[compared], "tuning_by_strength": dict(zip(STRENGTHS, means.tolist(), strict=True)),
    }
    save_json(root / "tuning_metrics.json", report)
    print(json.dumps(report, indent=2), flush=True)

    previous = load_predictions(meta / "predictions.csv")
    by_id = {row.image_id: row for row in test}
    test_rows = [by_id[row["image_id"]] for row in previous]
    if len(test_rows) != 2000 or len({row.image_id for row in test_rows}) != 2000 or any(
        row.user_id != saved["user_id"] for row, saved in zip(test_rows, previous, strict=True)
    ):
        raise ValueError("The saved meta-ranker manifest differs from the 2,000 test photos.")
    test_boxes = np.asarray([[float(row[key]) for key in COORDINATES] for row in previous])
    files = feature_shards(root, "test", test_rows, args.workers, partial(
        evaluate_batch, photos, colour, model, test_boxes, (0.0, STRENGTHS[compared]),
    ))
    write_test(root, test_rows, files, report, [float(row["meta_iou"]) for row in previous])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    parser.add_argument("--data-dir", type=Path, default=Path("dataset/track_a_data"))
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.output_dir is None:
        args.output_dir = args.artifacts / "track_a_fourth_pass"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args)


if __name__ == "__main__":
    main()
