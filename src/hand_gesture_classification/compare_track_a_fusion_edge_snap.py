"""Test a bounded image-gradient adjustment after Track A box fusion."""

import argparse
import csv
import fcntl
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

from .compare_track_a_edge_refinement import truth_corners
from .compare_track_a_rerankers import mean_gain_interval
from .compare_track_a_vote_fusion import SETTINGS as FUSION_SETTINGS
from .compare_track_a_vote_fusion import evaluate, fusion_inputs, paired_threshold
from .refine_track_a_boxes import ious_for_boxes
from .rerank_track_a_rectangles import load_predictions
from .train_track_a import image_path
from .train_track_a_full import SEED, save_json, saved_test_rows


SETTINGS = ((0.0, 0.0),) + tuple(
    (width, strength)
    for width in (0.04, 0.08, 0.12)
    for strength in (0.015, 0.025, 0.04, 0.06)
)
MIN_COVERAGE = 0.4
COORDINATES = ("left", "top", "right", "bottom")


def edge_position(normal, tangent, position, start, end, radius, minimum_strength):
    # Avoid corner responses by looking along the middle 60% of the side.
    trim = 0.2 * (end - start)
    first = max(0, int(np.ceil(start + trim - 0.5)))
    last = min(normal.shape[0], int(np.floor(end - trim - 0.5)) + 1)
    left = max(0, int(np.ceil(position - radius - 0.5)))
    right = min(normal.shape[1], int(np.floor(position + radius - 0.5)) + 1)
    if last - first < 3 or right <= left:
        return position

    strength = normal[first:last, left:right]
    aligned = (strength >= minimum_strength) & (strength >= 1.2 * tangent[first:last, left:right])
    covered = aligned.mean(axis=0) >= MIN_COVERAGE
    centers = np.arange(left, right) + 0.5
    proximity = 1.0 - 0.35 * np.abs(centers - position) / radius
    score = covered * np.where(aligned, strength, 0).mean(axis=0) * proximity
    best = int(score.argmax())
    if score[best] == 0 or left + best == int(np.floor(position)):
        return position
    return centers[best]


def snap_box(box, gradients, search_width, minimum_strength):
    if search_width == 0 or np.any(box[2:] <= box[:2]):
        return box
    vertical, horizontal = gradients
    height, width = vertical.shape
    scale = np.array([width, height, width, height])
    left, top, right, bottom = box * scale
    x_radius = (right - left) * search_width
    y_radius = (bottom - top) * search_width
    snapped = np.asarray((
        edge_position(vertical, horizontal, left, top, bottom, x_radius, minimum_strength),
        edge_position(horizontal.T, vertical.T, top, left, right, y_radius, minimum_strength),
        edge_position(vertical, horizontal, right, top, bottom, x_radius, minimum_strength),
        edge_position(horizontal.T, vertical.T, bottom, left, right, y_radius, minimum_strength),
    ))
    # Preserve unshifted coordinates without introducing floating-point drift.
    return np.where(snapped == box * scale, box, snapped / scale)


def image_gradients(path):
    with Image.open(path) as photo:
        gray = photo.convert("L")
        gray.thumbnail((384, 384), Image.Resampling.LANCZOS)
    pixels = np.asarray(gray, dtype=np.float32) / 255.0
    if min(pixels.shape) < 2:
        return None
    dy, dx = np.gradient(gaussian_filter(pixels, 0.85))
    return np.abs(dx), np.abs(dy)


def score(photos, rows, baseline_boxes, settings):
    scores, boxes = [], []
    needs_gradients = any(width > 0 for width, _ in settings)
    for row, original in zip(rows, baseline_boxes, strict=True):
        gradients = None
        if needs_gradients and np.all(original[2:] > original[:2]):
            gradients = image_gradients(image_path(photos, row))
        candidates = np.asarray([
            snap_box(original, gradients, *setting) if gradients is not None else original
            for setting in settings
        ])
        boxes.append(candidates)
        scores.append(ious_for_boxes(candidates, truth_corners(np.asarray(row.box))))
    return np.asarray(scores), np.asarray(boxes)


def run(data_dir, root, output):
    cache, tuning, test = fusion_inputs(data_dir, root)
    photos = data_dir / "photos/train"
    fusion_dir = root / "vote_fusion"
    fusion = json.loads((fusion_dir / "metrics.json").read_text())
    fusion_setting = fusion["minimum_neighbor_iou"], fusion["movement_fraction"]
    fusion_scores, fusion_boxes = evaluate(
        cache / "tuning", tuning, fusion["fixed_blend_weight"], fusion["geometric_vote_weight"],
        (FUSION_SETTINGS[0], fusion_setting),
    )
    tuning_scores, _ = score(photos, tuning, fusion_boxes[:, 1], SETTINGS)
    np.testing.assert_allclose(tuning_scores[:, 0], fusion_scores[:, 1], atol=1e-12, rtol=1e-10)
    means = tuning_scores.mean(axis=0)
    fusion_tuning = next(item["mean_iou"] for item in fusion["tuning_mean_iou"]
                         if (item["minimum_neighbor_iou"], item["movement_fraction"]) == fusion_setting)
    np.testing.assert_allclose(means[0], fusion_tuning, atol=1e-12, rtol=1e-10)
    moving_index = 1 + int(means[1:].argmax())
    best_moving = SETTINGS[moving_index]
    selected_method = "edge_snap" if means[moving_index] > means[0] else "fusion"
    tuning_metrics = {
        "tuning_photos": len(tuning),
        "tuning_selected_method": selected_method,
        "best_moving_search_width_fraction": best_moving[0],
        "best_moving_minimum_gradient": best_moving[1],
        "tuning_mean_iou": [
            {"search_width_fraction": width, "minimum_gradient": strength, "mean_iou": float(mean)}
            for (width, strength), mean in zip(SETTINGS, means, strict=True)
        ],
    }
    save_json(output / "tuning_metrics.json", tuning_metrics)
    print(f"Tuning selected {selected_method}. Best moving setting used width {best_moving[0]:g} "
          f"and minimum gradient {best_moving[1]:g}; mean IoU {means[moving_index]:.4f} vs {means[0]:.4f}.", flush=True)

    saved = saved_test_rows(test, root / "predictions.csv")
    previous = load_predictions(fusion_dir / "predictions.csv")
    identity = [(row["image_id"], row["user_id"]) for row in saved]
    if identity != [(row["image_id"], row["user_id"]) for row in previous]:
        raise ValueError("The saved box fusion uses a different test manifest.")
    test_by_id = {row.image_id: row for row in test}
    rows = [test_by_id[image_id] for image_id, _ in identity]
    original = np.asarray([[float(row[f"fused_{side}"]) for side in COORDINATES] for row in previous])
    test_scores, boxes = score(photos, rows, original, (SETTINGS[0], best_moving))
    baseline, snapped = test_scores.T
    np.testing.assert_allclose(baseline, [float(row["fusion_iou"]) for row in previous], atol=1e-12, rtol=1e-10)
    metrics = tuning_metrics | {
        "test_photos": len(rows),
        "boxes_moved": int(np.any(boxes[:, 1] != original, axis=1).sum()),
        "baseline_mean_iou": float(baseline.mean()),
        "snapped_mean_iou": float(snapped.mean()),
        "mean_iou_gain_ci_95_by_user": mean_gain_interval(snapped - baseline, [user for _, user in identity], SEED),
        "iou_at_least_0_5": paired_threshold(baseline, snapped, 0.5, label="snapped"),
        "iou_at_least_0_75": paired_threshold(baseline, snapped, 0.75, label="snapped"),
    }
    temporary = output / "predictions.csv.tmp"
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("image_id", "user_id", "fusion_iou", "snapped_iou",
                         *(f"snapped_{side}" for side in COORDINATES)))
        writer.writerows(
            (*pair, *ious, *coordinates) for pair, ious, coordinates in zip(identity, test_scores, boxes[:, 1], strict=True)
        )
    temporary.replace(output / "predictions.csv")
    save_json(output / "metrics.json", metrics)
    print(json.dumps({key: value for key, value in metrics.items() if key != "tuning_mean_iou"}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("dataset/track_a_data"))
    parser.add_argument("--reranker-dir", type=Path, default=Path("artifacts/track_a_boosted_rerank_full_30000"))
    args = parser.parse_args()
    output = args.reranker_dir / "fusion_edge_snap"
    output.mkdir(exist_ok=True)
    with (output / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args.data_dir, args.reranker_dir, output)


if __name__ == "__main__":
    main()
