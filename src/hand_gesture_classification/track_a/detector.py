"""Stage 1 (Detector): fast sliding-window proposal generation and hard-negative mining."""

from pathlib import Path

import numpy as np
from PIL import Image
from xgboost import Booster, XGBClassifier

from .channel_map import ChannelMap
from .geometry import grids, image_path, ious_for_boxes, ranked_nms, truth_corners

PRESCREEN_ROUNDS = 24
PRESCREEN_PER_TEMPLATE = 128


def scan_rectangles(
    image: Image.Image, channels: ChannelMap, detector: Booster
) -> tuple[np.ndarray, np.ndarray]:
    """Score every half-stride window, then apply all trees to each grid's strongest windows."""
    boxes, margins = [], []
    rounds = min(PRESCREEN_ROUNDS, detector.num_boosted_rounds())
    for grid in grids(image.size):
        candidates = grid.all_boxes()
        features = channels.features(candidates)
        if len(candidates) > PRESCREEN_PER_TEMPLATE and rounds < detector.num_boosted_rounds():
            early = detector.inplace_predict(features, iteration_range=(0, rounds), predict_type="margin")
            selected = np.argpartition(early, -PRESCREEN_PER_TEMPLATE)[-PRESCREEN_PER_TEMPLATE:]
            selected.sort()
            candidates, features = candidates[selected], features[selected]
        boxes.append(candidates)
        margins.append(detector.inplace_predict(features, predict_type="margin"))
    if boxes:
        return np.concatenate(boxes), np.concatenate(margins)
    return np.empty((0, 4)), np.empty(0)


def sampled_windows(
    size: tuple[int, int], truth: np.ndarray, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Sample positive, near-miss, and background windows around a ground-truth box."""
    layouts = tuple(grids(size))
    if not layouts:
        return np.empty((0, 4)), np.empty(0, dtype=np.int8)
    center = (truth[:2] + truth[2:]) / 2
    nearby = np.unique(np.concatenate([layout.nearby_boxes(center) for layout in layouts]), axis=0)
    overlap = ious_for_boxes(nearby, truth)
    possible = np.argsort(-overlap, kind="stable")
    positives = possible[overlap[possible] >= 0.65][:12]
    if not len(positives):
        positives = possible[:1]
    near = np.flatnonzero((overlap >= 0.1) & (overlap <= 0.4))
    near = rng.choice(near, min(len(near), 8), replace=False)
    background = []
    for selection in rng.integers(len(layouts), size=48):
        layout = layouts[selection]
        box = layout.boxes(np.array([rng.integers(layout.columns)]), np.array([rng.integers(layout.rows)]))
        if ious_for_boxes(box, truth)[0] < 0.1:
            background.append(box[0])
            if len(background) == 16:
                break
    boxes = np.concatenate((nearby[positives], nearby[near], np.asarray(background).reshape(-1, 4)))
    labels = np.r_[np.ones(len(positives), dtype=np.int8), np.zeros(len(boxes) - len(positives), dtype=np.int8)]
    return boxes, labels


def _detector_samples(images: Path, start: int, rows: list, seed: int) -> dict[str, np.ndarray]:
    features, labels = [], []
    for index, row in enumerate(rows, start=start):
        with Image.open(image_path(images, row)) as image:
            truth = truth_corners(np.asarray(row.box))
            boxes, target = sampled_windows(image.size, truth, np.random.default_rng(seed + index))
            if len(boxes):
                features.append(ChannelMap(image).features(boxes))
                labels.append(target)
    return {
        "features": np.concatenate(features) if features else np.empty((0, ChannelMap.feature_width), dtype=np.float32),
        "labels": np.concatenate(labels) if labels else np.empty(0, dtype=np.int8),
    }


def _mined_samples(images: Path, detector: Booster, rows: list) -> np.ndarray:
    features = []
    for row in rows:
        with Image.open(image_path(images, row)) as image:
            truth = truth_corners(np.asarray(row.box))
            channels = ChannelMap(image)
            boxes, scores = scan_rectangles(image, channels, detector)
            background = (ious_for_boxes(boxes, truth) <= 0.4) & (scores > 0)
            selected = ranked_nms(boxes[background], scores[background], 0.3, 8)
            if len(selected):
                features.append(channels.features(boxes[background][selected]))
    return np.concatenate(features) if features else np.empty((0, ChannelMap.feature_width), dtype=np.float32)


def _fit_window_classifier(features, labels, workers, seed, *, preliminary):
    positive_weight = float((labels == 0).sum()) / max(int((labels == 1).sum()), 1)
    params = {"n_estimators": 100, "learning_rate": 0.1} if preliminary else {
        "n_estimators": 200, "learning_rate": 0.08, "subsample": 0.8, "colsample_bytree": 0.7,
    }
    model = XGBClassifier(
        **params, max_depth=5 if preliminary else 6, scale_pos_weight=positive_weight,
        tree_method="hist", n_jobs=workers, random_state=seed,
    )
    return model.fit(features, labels).get_booster()


def fit_detector(run, stage, images: Path, rows: list, mining_rows: list, workers: int, *, seed: int = 42) -> Booster:
    """Train a ChannelMap XGBClassifier with one round of hard-negative mining."""
    batches = run.batches(
        f"{stage}/initial", _detector_samples, workers,
        ((images, start, rows[start:start + 256], seed) for start in range(0, len(rows), 256)),
    )
    features = [batch["features"] for batch in batches]
    labels = np.concatenate([batch["labels"] for batch in batches])
    if len(np.unique(labels)) < 2:
        raise ValueError("Detector training needs both hand and background windows.")

    def fit_preliminary():
        return _fit_window_classifier(np.concatenate(features), labels, workers, seed, preliminary=True)

    detector = run.checkpoint(f"{stage}/preliminary", fit_preliminary)
    mined = run.batches(
        f"{stage}/mined", _mined_samples, workers,
        ((images, detector, mining_rows[start:start + 256]) for start in range(0, len(mining_rows), 256)),
    )
    targets = np.concatenate((labels, np.zeros(sum(map(len, mined)), dtype=np.int8)))
    return _fit_window_classifier(np.concatenate([*features, *mined]), targets, workers, seed, preliminary=False)
