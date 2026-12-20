"""Measure whether colour-contour proposals improve the frozen HOG shortlist."""

import argparse
import csv
import fcntl
import json
from functools import partial
from pathlib import Path

import joblib
import numpy as np
from PIL import Image

from .color_contours import ContourSettings, contour_candidates
from .compare_track_a_edge_refinement import EDGES, apply_edge_pass, digest, truth_corners
from .compare_track_a_final_crop_blend import load_edges
from .compare_track_a_refined_crops import crop_features, full_model_candidates, read_arrays
from .compare_track_a_rerankers import mean_gain_interval, summarize
from .data import read_annotations, split_by_person
from .refine_track_a_boxes import ious_for_boxes, refine_boxes
from .rerank_track_a_rectangles import ASPECT_RATIOS, load_predictions, rectangle_features
from .train_track_a import image_path
from .train_track_a_full import SEED, feature_shards, save_json, saved_test_rows


CONTOUR_LIMIT = 10
DUPLICATE_IOU = 0.70
METHODS = ("hog", "mixed_raw_contours", "mixed_refined_contours", "expanded_refined_contours")
CSV_COLUMNS = (*METHODS, "hog_budget", "contours_added", "best_raw_contour", "best_refined_contour")


def select_contours(photo, settings, ranker, raw_hog, limit):
    return ranked_contours(photo, settings, ranker, raw_hog, limit)[0]


def ranked_contours(photo, settings, ranker, raw_hog, limit):
    candidates = contour_candidates(photo, settings)
    if limit <= 0 or not candidates:
        return np.empty((0, 4)), np.empty(0)
    scores = ranker.predict([candidate.features for candidate in candidates])
    scale = np.array((*photo.size, *photo.size))
    selected, selected_scores = [], []
    for index in np.argsort(-scores, kind="stable"):
        box = np.asarray(candidates[index].box) / scale
        if np.any(ious_for_boxes(raw_hog, box) >= DUPLICATE_IOU):
            continue
        if selected and np.any(ious_for_boxes(np.asarray(selected), box) >= DUPLICATE_IOU):
            continue
        selected.append(box)
        selected_scores.append(scores[index])
        if len(selected) == limit:
            break
    return np.asarray(selected).reshape(-1, 4), np.asarray(selected_scores)


def retained_hog_indices(squares, rank, replacements):
    if not replacements:
        return np.arange(len(rank))
    aspect_order = np.argsort(rank[squares:], kind="stable")
    return np.r_[np.arange(squares), squares + aspect_order[:-replacements]]


def contour_vectors(photo, boxes, square_boxes, square_vectors):
    overlaps = np.column_stack([ious_for_boxes(square_boxes, box) for box in boxes])
    seeds = overlaps.argmax(axis=0)
    no_overlap = overlaps.max(axis=0) == 0
    if np.any(no_overlap):
        square_centres = (square_boxes[:, :2] + square_boxes[:, 2:]) / 2
        contour_centres = (boxes[:, :2] + boxes[:, 2:]) / 2
        distances = ((square_centres[:, None] - contour_centres[None, no_overlap]) ** 2).sum(axis=2)
        seeds[no_overlap] = distances.argmin(axis=0)
    width, height = ((boxes[:, 2:] - boxes[:, :2]) * photo.size).T
    return rectangle_features(photo.convert("L"), boxes, square_vectors[seeds, :-1], width / height)


def score_batch(photos, model, edge_models, contour_settings, contour_ranker, _start, rows):
    scores = np.zeros((len(rows), len(CSV_COLUMNS)))
    for index, row in enumerate(rows):
        with Image.open(image_path(photos, row)) as photo:
            found = full_model_candidates(photo, model)
            if found is None:
                continue
            raw, vectors, _, first = found
            budget = len(raw)
            squares = budget // (1 + len(ASPECT_RATIOS))
            contours = select_contours(photo, contour_settings, contour_ranker, raw, min(CONTOUR_LIMIT, budget - squares))
            if len(contours):
                extra = contour_vectors(photo, contours, raw[:squares], vectors[:squares])
                corrected = refine_boxes(contours, extra, model["refiners"])
                first = np.concatenate((first, corrected))
                vectors = np.concatenate((vectors, extra))
            final = first
            for refiners in edge_models:
                features, = crop_features(photo, (final,), vectors, model["colour"])
                final = apply_edge_pass(final, features, refiners)
        truth = truth_corners(np.asarray(row.box))
        hog = ious_for_boxes(final[:budget], truth)
        raw_contour = refined_contour = 0.0
        mixed_hog = float(hog.max())
        if len(contours):
            keep = retained_hog_indices(squares, vectors[:budget, -6], len(contours))
            mixed_hog = float(hog[keep].max())
            raw_contour = float(ious_for_boxes(contours, truth).max())
            refined_contour = float(ious_for_boxes(final[budget:], truth).max())
        scores[index] = (
            hog.max(), max(mixed_hog, raw_contour), max(mixed_hog, refined_contour),
            max(hog.max(), refined_contour), budget, len(contours), raw_contour, refined_contour,
        )
    return {"scores": scores}


def report(root, saved, prior, scores):
    ids = [(row["image_id"], row["user_id"]) for row in saved]
    if ids != [(row["image_id"], row["user_id"]) for row in prior]:
        raise ValueError("The saved HOG baseline uses a different set of test photos.")
    baseline = scores[:, 0]
    np.testing.assert_allclose(baseline, [float(row["best_third_pass"]) for row in prior], atol=1e-12, rtol=1e-10)
    users = [row["user_id"] for row in saved]
    previous_hit = baseline >= 0.5
    metrics = {
        "test_photos": len(saved),
        "test_users": len(set(users)),
        "mean_hog_budget": float(scores[:, 4].mean()),
        "mean_contours_added": float(scores[:, 5].mean()),
        "photos_with_contours_added": int((scores[:, 5] > 0).sum()),
        "hog_misses_at_0_5": int((~previous_hit).sum()),
    }
    for key, values in zip(METHODS, scores[:, :len(METHODS)].T, strict=True):
        success = values >= 0.5
        metrics[key] = summarize(values) | {
            "recovered_photos": int((~previous_hit & success).sum()),
            "lost_photos": int((previous_hit & ~success).sum()),
            "mean_iou_change_ci_95_by_user": mean_gain_interval(values - baseline, users, SEED),
        }
    temp = root / "predictions.csv.tmp"
    with temp.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("image_id", "user_id", *CSV_COLUMNS))
        writer.writerows((*identity, *values) for identity, values in zip(ids, scores, strict=True))
    temp.replace(root / "predictions.csv")
    save_json(root / "metrics.json", metrics)
    print(json.dumps(metrics, indent=2), flush=True)


def run(args):
    art, root = args.artifacts, args.output_dir
    full = art / "track_a_full"
    second = art / "track_a_edge_refinement"
    third = art / "track_a_edge_refinement_third"
    colour = art / "track_a_contour_stages"
    full_path, test_path = full / "model.joblib", full / "predictions.csv"
    baseline = json.loads((third / "run.json").read_text())
    annotation_path = args.data_dir / "train.csv"
    if digest(annotation_path) != baseline["data"]["annotations_sha256"]:
        raise ValueError("The annotation file differs from the frozen comparison.")
    if digest(full_path) != baseline["model_sha256"] or digest(test_path) != baseline["test_sha256"]:
        raise ValueError("The full HOG model or test manifest differs from the three-pass run.")
    if [digest(second / f"{edge}.joblib") for edge in EDGES] != baseline["second_pass_sha256"]:
        raise ValueError("The saved second-pass refiner changed.")
    contour_settings = ContourSettings(**json.loads((colour / "metrics.json").read_text())["selected_settings"])
    contour_path = colour / "model.joblib"
    metadata = {
        "base": baseline, "contour_limit": CONTOUR_LIMIT, "duplicate_iou": DUPLICATE_IOU,
        "third_refiner_sha256": [digest(third / f"{edge}.joblib") for edge in EDGES],
        "third_predictions_sha256": digest(third / "predictions.csv"),
        "contour_settings_sha256": digest(colour / "metrics.json"),
        "contour_ranker_sha256": digest(contour_path),
    }
    config = root / "run.json"
    if config.exists() and json.loads(config.read_text()) != metadata:
        raise ValueError("The saved comparison checkpoints belong to a different run.")
    save_json(config, metadata)
    _, test = split_by_person(list(read_annotations(annotation_path)), test_size=0.2, seed=SEED)
    saved = saved_test_rows(test, test_path)
    by_id = {row.image_id: row for row in test}
    rows = [by_id[row["image_id"]] for row in saved]
    score = partial(
        score_batch, args.data_dir / "photos/train", joblib.load(full_path),
        (load_edges(second), load_edges(third)), contour_settings, joblib.load(contour_path),
    )
    files = feature_shards(root, "test", rows, args.workers, score)
    report(root, saved, load_predictions(third / "predictions.csv"), read_arrays(files, "scores"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("dataset/track_a_data"))
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if args.output_dir is None:
        args.output_dir = args.artifacts / "track_a_contour_proposals"
    if args.workers < 1:
        parser.error("The number of workers must be positive.")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args)


if __name__ == "__main__":
    main()
