"""Learn box corrections from fold-held-out candidates while holding ranking fixed."""

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path
from random import Random

import joblib
import numpy as np
from PIL import Image
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.svm import LinearSVC

from .data import HandAnnotation, read_annotations, split_by_person
from .detection import Box, box_iou
from .rerank_track_a import BoxRanker, best_ranked_index, ranking_features, shortlist, shortlist_sizes
from .train_track_a import image_path


TRAIN_MIN_IOU = 0.25
MAX_SHIFT = 0.5
MAX_SIZE_RATIO = 2.0


def cached_box_geometry(
    features: np.ndarray, ious: np.ndarray, rows: list[HandAnnotation], limit: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Match each candidate to its photo and check that its IoU matches the cache."""
    counts = shortlist_sizes(features[:, -5], limit)
    if len(rows) != len(counts):
        raise ValueError("The cache must contain a shortlist for every training photo in order.")
    truth = np.repeat(np.asarray([row.box for row in rows]), counts, axis=0)
    anchors = features[:, -4:].astype(np.float64)
    if np.any(anchors[:, 2:] <= 0) or not np.allclose(
        ious_for_boxes(anchor_corners(anchors), np.hstack((truth[:, :2], truth[:, :2] + truth[:, 2:]))),
        ious, atol=2e-6, rtol=1e-5,
    ):
        raise ValueError("Reconstructed candidate IoUs do not match the cache.")
    return anchors, truth, counts


def anchor_corners(anchors: np.ndarray) -> np.ndarray:
    half_sizes = anchors[:, 2:] / 2
    return np.hstack((anchors[:, :2] - half_sizes, anchors[:, :2] + half_sizes))


def ious_for_boxes(boxes: np.ndarray, truth: np.ndarray) -> np.ndarray:
    overlap = np.maximum(0, np.minimum(boxes[:, 2:], truth[..., 2:]) - np.maximum(boxes[:, :2], truth[..., :2]))
    intersection = overlap.prod(axis=1)
    union = (boxes[:, 2:] - boxes[:, :2]).prod(axis=1) + (truth[..., 2:] - truth[..., :2]).prod(axis=-1) - intersection
    return intersection / union


def correction_targets(anchors: np.ndarray, truth: np.ndarray) -> np.ndarray:
    truth_center = truth[:, :2] + truth[:, 2:] / 2
    shifts = (truth_center - anchors[:, :2]) / anchors[:, 2:]
    size_changes = np.log(truth[:, 2:] / anchors[:, 2:])
    return np.hstack((shifts, size_changes))


def refinement_targets(
    features: np.ndarray, ious: np.ndarray, rows: list[HandAnnotation], limit: int
) -> tuple[np.ndarray, np.ndarray]:
    anchors, truth, _ = cached_box_geometry(features, ious, rows, limit)
    matched = ious >= TRAIN_MIN_IOU
    return features[matched], correction_targets(anchors[matched], truth[matched])


def fit_refiners(features: np.ndarray, targets: np.ndarray, seed: int) -> tuple[HistGradientBoostingRegressor, ...]:
    return tuple(
        HistGradientBoostingRegressor(max_iter=100, max_leaf_nodes=15, min_samples_leaf=40, random_state=seed)
        .fit(features, target)
        for target in targets.T
    )


def refine_boxes(
    boxes: np.ndarray, features: np.ndarray, models: tuple[HistGradientBoostingRegressor, ...],
    *, max_shift: float = MAX_SHIFT, max_size_ratio: float = MAX_SIZE_RATIO,
) -> np.ndarray:
    """Refine normalized corner boxes while keeping them inside the image."""
    sizes = boxes[:, 2:] - boxes[:, :2]
    deltas = np.column_stack([model.predict(features) for model in models])
    centers = (boxes[:, :2] + boxes[:, 2:]) / 2 + np.clip(deltas[:, :2], -max_shift, max_shift) * sizes
    log_limit = np.log(max_size_ratio)
    half = sizes * np.exp(np.clip(deltas[:, 2:], -log_limit, log_limit)) / 2
    return np.hstack((np.maximum(0, centers - half), np.minimum(1, centers + half)))


def refined_box(
    box: Box, features: np.ndarray, models: tuple[HistGradientBoostingRegressor, ...]
) -> Box:
    """Refine a normalized corner box, keeping it inside the image."""
    left, top, right, bottom = refine_boxes(np.asarray([box]), features[None, :], models)[0]
    return float(left), float(top), float(right), float(bottom)


@dataclass(frozen=True)
class RefinementPrediction:
    image_id: str
    original_box: Box
    refined_box: Box
    original_iou: float
    refined_iou: float


def score_photo(
    photos: Path, row: HandAnnotation, detector: LinearSVC, ranker: BoxRanker,
    models: tuple[HistGradientBoostingRegressor, ...], reference: dict,
) -> RefinementPrediction:
    with Image.open(image_path(photos, row)) as photo:
        windows = shortlist(photo, detector, reference["shortlist_limit"], reference["nms_iou"])
        if not windows:
            empty = (0.0, 0.0, 0.0, 0.0)
            return RefinementPrediction(row.image_id, empty, empty, 0.0, 0.0)
        features = ranking_features(windows, photo.size, reference["hog_grid"])
        chosen = best_ranked_index(ranker, features)
        left, top, right, bottom = windows[chosen].box
        box = (left / photo.width, top / photo.height, right / photo.width, bottom / photo.height)
        refined = refined_box(box, features[chosen], models)
        x, y, w, h = row.box
        truth = (x, y, x + w, y + h)
        return RefinementPrediction(row.image_id, box, refined, box_iou(box, truth), box_iou(refined, truth))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("dataset/track_a_data"))
    parser.add_argument("--cache-dir", type=Path, default=Path("artifacts/track_a_reranked_top50_nms50"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/track_a_refined"))
    args = parser.parse_args()

    reference = json.loads((args.cache_dir / "metrics.json").read_text(encoding="utf-8"))
    seed = reference["seed"]
    all_rows = list(read_annotations(args.data_dir / "train.csv"))
    train, test = split_by_person(all_rows, test_size=0.2, seed=seed)
    train_sample = Random(seed).sample(train, reference["train_photos"])
    test_sample = Random(seed).sample(test, reference["local_test_photos"])
    if {row.user_id for row in train_sample} & {row.user_id for row in test_sample}:
        raise ValueError("A training person appears in the local test sample.")
    with np.load(args.cache_dir / "training_candidates.npz") as cache:
        features, targets = refinement_targets(cache["features"], cache["ious"], train_sample, reference["shortlist_limit"])
    if not len(features):
        raise ValueError("No cached boxes meet the minimum overlap for refinement.")

    print(f"Fitting four box corrections on {len(features):,} overlapping candidates.", flush=True)
    models = fit_refiners(features, targets, seed)
    detector = joblib.load(reference["detector"])
    ranker = joblib.load(args.cache_dir / "reranker.joblib")
    with (args.cache_dir / "local_predictions.csv").open(encoding="utf-8", newline="") as source:
        saved_predictions = list(csv.DictReader(source))
    if [row.image_id for row in test_sample] != [row["image_id"] for row in saved_predictions]:
        raise ValueError("The local test IDs must match the saved reranker results.")

    print(f"Scoring boxes before and after refinement on {len(test_sample):,} photos.", flush=True)
    photos = args.data_dir / "photos/train"
    results = [score_photo(photos, row, detector, ranker, models, reference) for row in test_sample]
    for result, saved in zip(results, saved_predictions, strict=True):
        x, y, w, h = (float(saved[key]) for key in "xywh")
        if not np.allclose(result.original_box, (x, y, x + w, y + h)) or not np.isclose(
            result.original_iou, float(saved["reranked_iou"]), atol=1e-12, rtol=1e-10
        ):
            raise ValueError(f"The fixed reranker selected a different box for {result.image_id}.")

    before, after = (np.asarray([getattr(row, field) for row in results]) for field in ("original_iou", "refined_iou"))
    metrics = {
        "local_test_photos": len(results),
        "training_candidates_used": len(features),
        "training_min_iou": TRAIN_MIN_IOU,
        "max_relative_shift": MAX_SHIFT,
        "max_size_ratio": MAX_SIZE_RATIO,
        "detector": reference["detector"],
        "reranker": str(args.cache_dir / "reranker.joblib"),
        "before": {"mean_iou": float(before.mean()), "fraction_iou_at_least_0_5": float((before >= 0.5).mean())},
        "after": {"mean_iou": float(after.mean()), "fraction_iou_at_least_0_5": float((after >= 0.5).mean())},
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(models, args.output_dir / "refiner.joblib")
    (args.output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    with (args.output_dir / "local_predictions.csv").open("w", encoding="utf-8", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(["image_id", "left", "top", "right", "bottom", "original_iou", "refined_iou"])
        writer.writerows((row.image_id, *row.refined_box, row.original_iou, row.refined_iou) for row in results)
    for label in ("before", "after"):
        scores = metrics[label]
        print(f"{label}: mean IoU {scores['mean_iou']:.4f}, share at IoU ≥ 0.5 {scores['fraction_iou_at_least_0_5']:.2%}.")


if __name__ == "__main__":
    main()
