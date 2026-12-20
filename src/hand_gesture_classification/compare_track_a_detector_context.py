"""Compare matched HOG and HOG-plus-context linear window detectors."""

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

from .compare_track_a_edge_refinement import EDGES, apply_edge_pass, digest, truth_corners
from .compare_track_a_final_crop_blend import load_edges
from .compare_track_a_refined_crops import crop_features, read_arrays
from .compare_track_a_rerankers import mean_gain_interval, summarize
from .data import normalized_box_to_pixels, read_annotations, split_by_person
from .detection import (
    BLOCK_SIZE, BLOCKS_PER_WINDOW, STRIDE, WINDOW_SIZE, ScoredWindow, aligned_hand_windows,
    crop_detection_window, hog_blocks, image_pyramid, non_maximum_suppression,
    sample_training_windows, scanner_hog, window_box,
)
from .refine_track_a_boxes import ious_for_boxes, refine_boxes
from .rerank_track_a import ranking_features
from .rerank_track_a_rectangles import expanded_candidates, load_predictions
from .train_track_a import annotated_box, image_path
from .train_track_a_full import SEED, feature_shards, fit_detector, save_json, saved_test_rows


TRAIN_PHOTOS = 10_000
CONTEXT_GRID = 3
CONTEXT_SCALE = 2
CONTEXT_CHANNELS = 6
CONTEXT_RESOLUTION = 384
HOG_WIDTH = BLOCKS_PER_WINDOW ** 2 * BLOCK_SIZE ** 2 * 9
FEATURE_WIDTH = HOG_WIDTH + CONTEXT_GRID ** 2 * CONTEXT_CHANNELS
TOP_K = (1, 5, 50)


class ContextMap:
    """Compute colour and edge averages over 2× window neighbourhoods."""

    def __init__(self, photo: Image.Image):
        image = photo.convert("YCbCr")
        image.thumbnail((CONTEXT_RESOLUTION, CONTEXT_RESOLUTION), Image.Resampling.BILINEAR)
        self.scale = np.asarray(image.size) / photo.size
        self.size = np.asarray(image.size)
        colour = np.asarray(image, dtype=np.float32) / 255
        y = colour[..., 0]
        dx = np.abs(np.diff(y, axis=1, prepend=y[:, :1]))
        dy = np.abs(np.diff(y, axis=0, prepend=y[:1, :]))
        values = np.dstack((colour - 0.5, dx, dy, np.hypot(dx, dy) / np.sqrt(np.float32(2))))
        self.integral = np.pad(values.cumsum(axis=0, dtype=np.float64).cumsum(axis=1), ((1, 0), (1, 0), (0, 0)))

    def features(self, boxes):
        start = boxes[:, :2]
        size = boxes[:, 2:] - start
        fractions = np.linspace((1 - CONTEXT_SCALE) / 2, (1 + CONTEXT_SCALE) / 2, CONTEXT_GRID + 1)
        edges = (start[:, None] + size[:, None] * fractions[None, :, None]) * self.scale
        x, y = np.moveaxis(np.clip(np.rint(edges), 0, self.size).astype(np.intp), -1, 0)
        left, right = x[:, None, :-1], x[:, None, 1:]
        top, bottom = y[:, :-1, None], y[:, 1:, None]
        counts = self.integral[bottom, right] - self.integral[top, right] - self.integral[bottom, left] + self.integral[top, left]
        area = ((right - left) * (bottom - top))[..., None]
        means = np.divide(counts, area, out=np.zeros_like(counts), where=area > 0)
        return means.reshape(len(boxes), CONTEXT_GRID ** 2 * CONTEXT_CHANNELS).astype(np.float32)


def scanner_context_levels(photo, context):
    for level in image_pyramid(photo):
        hog = scanner_hog(level)
        sy, sx = np.indices(hog.shape[:2]) * STRIDE
        scale_x, scale_y = photo.width / level.width, photo.height / level.height
        boxes = np.stack((sx * scale_x, sy * scale_y, (sx + WINDOW_SIZE) * scale_x, (sy + WINDOW_SIZE) * scale_y), axis=-1)
        local = context.features(boxes.reshape(-1, 4)).reshape(*hog.shape[:2], FEATURE_WIDTH - HOG_WIDTH)
        yield hog, local, scale_x, scale_y


def scan(photo, models, context):
    windows = [[] for _ in models]
    for hog, local, scale_x, scale_y in scanner_context_levels(photo, context):
        for index, model in enumerate(models):
            score = window_margins(hog, local, model)
            for y, x in np.argwhere(score > 0):
                # Keep the original HOG descriptor for downstream geometry and ranking.
                box = window_box(int(x) * STRIDE, int(y) * STRIDE, scale_x, scale_y)
                windows[index].append(ScoredWindow(box, float(score[y, x]), hog[y, x]))
    return windows


def window_margins(hog, local, model):
    coefficients = model.coef_[0].astype(np.float32)
    score = np.einsum("ijk,k->ij", hog, coefficients[:HOG_WIDTH]) + np.float32(model.intercept_[0])
    if len(coefficients) > HOG_WIDTH:
        score += np.einsum("ijk,k->ij", local, coefficients[HOG_WIDTH:])
    return score


def initial_photo(photo, row, index, context):
    truth = normalized_box_to_pixels(row.box, photo.size)
    positive, backgrounds = sample_training_windows(truth, photo.size, Random(SEED + index))
    boxes = [positive, *backgrounds]
    hog = [hog_blocks(crop_detection_window(photo, box)).ravel() for box in boxes]
    aligned = aligned_hand_windows(photo, annotated_box(row, photo.size))
    boxes.extend(window.box for window in aligned)
    hog.extend(window.features for window in aligned)
    appearance = context.features(np.asarray(boxes))
    return np.column_stack((np.stack(hog), appearance)), [1, *([0] * len(backgrounds)), *([1] * len(aligned))]


def initial_shard(photos, start, rows, *, keep_owners=False):
    banks, labels, owners = [], [], []
    for index, row in enumerate(rows, start=start):
        with Image.open(image_path(photos, row)) as photo:
            bank, labels_for_photo = initial_photo(photo, row, index, ContextMap(photo))
        banks.append(bank)
        labels.extend(labels_for_photo)
        owners.extend([index if keep_owners else 0] * len(bank))
    return {
        "features": np.concatenate(banks), "labels": np.asarray(labels, dtype=np.int8),
        "owners": np.asarray(owners, dtype=np.int32),
    }


def negative_bank(window_sets, context, truth):
    unique = {}
    for windows in window_sets:
        overlaps = ious_for_boxes(np.asarray([w.box for w in windows]).reshape(-1, 4), truth)
        negatives = (window for window, iou in zip(windows, overlaps, strict=True) if iou < 0.1)
        for window in non_maximum_suppression(negatives, limit=3):
            unique[window.box] = window.features
    if not unique:
        return np.empty((0, FEATURE_WIDTH), dtype=np.float32)
    return np.column_stack((np.stack(list(unique.values())), context.features(np.asarray(list(unique)))))


def negative_shard(photos, models, _start, rows):
    banks = []
    for row in rows:
        with Image.open(image_path(photos, row)) as photo:
            context = ContextMap(photo)
            truth = truth_corners(np.asarray(row.box)) * (*photo.size, *photo.size)
            banks.append(negative_bank(scan(photo, models, context), context, truth))
    features = np.concatenate(banks) if banks else np.empty((0, FEATURE_WIDTH), dtype=np.float32)
    return {
        "features": features, "labels": np.full(len(features), -1, dtype=np.int8),
        "models": np.zeros(len(features), dtype=np.int8),
    }


def refined_iou(photo, windows, model, edges, truth):
    if not windows:
        return 0.0
    settings = model["settings"]
    square = ranking_features(windows, photo.size, settings["hog_grid"])
    boxes = np.asarray([window.box for window in windows]) / (*photo.size, *photo.size)
    proposals, vectors, _, _ = expanded_candidates(photo, boxes, square, None)
    final = refine_boxes(proposals, vectors, model["refiners"])
    for edge_models in edges:
        features, = crop_features(photo, (final,), vectors, model["colour"])
        final = apply_edge_pass(final, features, edge_models)
    return float(ious_for_boxes(final, truth).max())


def score_batch(photos, detectors, model, edges, _start, rows):
    settings = model["settings"]
    scores = np.zeros((len(rows), len(detectors), len(TOP_K) + 1))
    for index, row in enumerate(rows):
        truth = truth_corners(np.asarray(row.box))
        with Image.open(image_path(photos, row)) as photo:
            for arm, candidates in enumerate(scan(photo, detectors, ContextMap(photo))):
                windows = non_maximum_suppression(
                    candidates, iou_threshold=settings["nms_iou"], limit=settings["shortlist_limit"],
                )
                if not windows:
                    continue
                overlap = ious_for_boxes(np.asarray([w.box for w in windows]) / (*photo.size, *photo.size), truth)
                scores[index, arm] = (*(overlap[:k].max() for k in TOP_K), refined_iou(photo, windows, model, edges, truth))
    return {"scores": scores}


def write_report(root, saved, reference, scores, training_count, negative_count):
    ids = [(r["image_id"], r["user_id"]) for r in saved]
    if ids != [(r["image_id"], r["user_id"]) for r in reference]:
        raise ValueError("The full detector comparison uses different test photos.")
    users = [r["user_id"] for r in saved]
    reports = {"training_photos": TRAIN_PHOTOS, "initial_training_windows": training_count,
               "shared_mined_windows": negative_count, "test_photos": len(saved), "test_users": len(set(users))}
    for arm, name in enumerate(("hog", "hog_context")):
        reports[name] = {
            **{f"top_{k}": summarize(scores[:, arm, i]) for i, k in enumerate(TOP_K)},
            "best_refined": summarize(scores[:, arm, -1]),
        }
    for level, label in ((2, "top_50"), (3, "best_refined")):
        before, after = scores[:, 0, level] >= 0.5, scores[:, 1, level] >= 0.5
        reports[f"{label}_recoveries"] = int((after & ~before).sum())
        reports[f"{label}_losses"] = int((before & ~after).sum())
    frozen_oracle = np.asarray([float(row["best_third_pass"]) for row in reference])
    reports["saved_full_hog_best_refined"] = summarize(frozen_oracle)
    reports["saved_full_hog_misses_recovered_by_context"] = int(((frozen_oracle < 0.5) & (scores[:, 1, -1] >= 0.5)).sum())
    reports["best_refined_mean_iou_gain_ci_95_by_user"] = mean_gain_interval(scores[:, 1, -1] - scores[:, 0, -1], users, SEED)
    columns = tuple(f"{arm}_{metric}" for arm in ("hog", "context") for metric in ("top_1", "top_5", "top_50", "best_refined"))
    temp = root / "predictions.csv.tmp"
    with temp.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("image_id", "user_id", *columns, "saved_full_hog_best_refined"))
        writer.writerows((*identity, *values.ravel(), old) for identity, values, old in zip(ids, scores, frozen_oracle, strict=True))
    temp.replace(root / "predictions.csv")
    save_json(root / "metrics.json", reports)
    print(json.dumps(reports, indent=2), flush=True)


def run(args):
    art, root = args.artifacts, args.output_dir
    full, second, third = (art / name for name in ("track_a_full", "track_a_edge_refinement", "track_a_edge_refinement_third"))
    model_path, test_path = full / "model.joblib", full / "predictions.csv"
    annotation = args.data_dir / "train.csv"
    reference = json.loads((third / "run.json").read_text())
    if (digest(annotation) != reference["data"]["annotations_sha256"]
        or digest(model_path) != reference["model_sha256"]
        or digest(test_path) != reference["test_sha256"]
        or [digest(second / f"{edge}.joblib") for edge in EDGES] != reference["second_pass_sha256"]):
        raise ValueError("The annotation, test manifest, or box refiners differ from the frozen comparison.")
    config = {
        "training_photos": TRAIN_PHOTOS, "context_grid": CONTEXT_GRID, "context_scale": CONTEXT_SCALE,
        "context_channels": CONTEXT_CHANNELS, "context_resolution": CONTEXT_RESOLUTION, "reference": reference,
        "third_refiner_sha256": [digest(third / f"{edge}.joblib") for edge in EDGES],
        "third_predictions_sha256": digest(third / "predictions.csv"),
    }
    checkpoint = root / "run.json"
    if checkpoint.exists() and json.loads(checkpoint.read_text()) != config:
        raise ValueError("The saved windows belong to a different detector comparison.")
    save_json(checkpoint, config)
    train, test = split_by_person(list(read_annotations(annotation)), test_size=0.2, seed=SEED)
    train = Random(SEED).sample(train, TRAIN_PHOTOS)
    saved = saved_test_rows(test, test_path)
    photos = args.data_dir / "photos/train"
    base = feature_shards(root, "initial_features", train, args.workers, partial(initial_shard, photos))
    folds = np.zeros(1, dtype=np.int8)  # Both pilot models fit on every training row.
    initial = tuple(
        fit_detector(root / f"initial_{name}.joblib", base, [], folds, 0, None, width)
        for name, width in (("hog", HOG_WIDTH), ("context", FEATURE_WIDTH))
    )
    negatives = feature_shards(root, "mined_negatives", train, args.workers, partial(negative_shard, photos, initial))
    detectors = tuple(
        fit_detector(root / f"detector_{name}.joblib", base, negatives, folds, 0, preliminary, width)
        for name, width, preliminary in zip(("hog", "context"), (HOG_WIDTH, FEATURE_WIDTH), initial, strict=True)
    )
    by_id = {row.image_id: row for row in test}
    rows = [by_id[row["image_id"]] for row in saved]
    score = partial(score_batch, photos, detectors, joblib.load(model_path), (load_edges(second), load_edges(third)))
    files = feature_shards(root, "test", rows, args.workers, score)
    write_report(root, saved, load_predictions(third / "predictions.csv"), read_arrays(files, "scores"),
                 len(read_arrays(base, "labels")), len(read_arrays(negatives, "labels")))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("dataset/track_a_data"))
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if args.output_dir is None:
        args.output_dir = args.artifacts / "track_a_detector_context"
    if args.workers < 1:
        parser.error("The number of workers must be positive.")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args)


if __name__ == "__main__":
    main()
