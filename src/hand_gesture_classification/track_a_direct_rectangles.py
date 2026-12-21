"""Train and scan boosted rectangular windows using pooled colour and edge channels."""

from dataclasses import dataclass

import numpy as np
from PIL import Image
from scipy.ndimage import uniform_filter

from .compare_track_a_edge_refinement import truth_corners
from .detection import PYRAMID_SCALE, STRIDE, WINDOW_SIZE
from .refine_track_a_boxes import ious_for_boxes
from .train_track_a import image_path
from .train_track_a_full import SEED


RATIOS = (0.5, 0.67, 1.0, 1.5, 2.0)
DIRECT_STRIDE = STRIDE // 2
TEMPLATES = tuple(
    (round(WINDOW_SIZE * np.sqrt(ratio)), round(WINDOW_SIZE / np.sqrt(ratio))) for ratio in RATIOS
)
CHANNEL_RESOLUTION = 384
POOL_GRID = 4
CHANNELS = 10
DIRECT_WIDTH = POOL_GRID**2 * CHANNELS
PRESCREEN_ROUNDS = 24
PRESCREEN_PER_TEMPLATE = 128


class ChannelMap:
    """Integral maps for YCbCr, gradient magnitude, and six unsigned orientations."""

    pool_grid = POOL_GRID
    feature_width = DIRECT_WIDTH
    gradient_normalization = None

    def __init__(self, photo):
        colour = photo.convert("YCbCr")
        colour.thumbnail((CHANNEL_RESOLUTION, CHANNEL_RESOLUTION), Image.Resampling.BILINEAR)
        values = np.asarray(colour, dtype=np.float32) / 255.0
        luminance = values[:, :, 0]
        dy, dx = np.gradient(luminance)
        magnitude = np.hypot(dx, dy)
        if self.gradient_normalization is not None:
            magnitude /= uniform_filter(magnitude, size=self.gradient_normalization) + 0.02
        bins = (np.arctan2(dy, dx) % np.pi) * (6 / np.pi)
        orientations = magnitude[..., None] * (bins.astype(np.intp)[..., None] == np.arange(6))
        channels = np.dstack((values, magnitude, orientations))
        self.size = np.asarray(colour.size)
        self.integral = np.pad(channels.cumsum(axis=0).cumsum(axis=1), ((1, 0), (1, 0), (0, 0)))

    def features(self, boxes):
        edges = boxes[:, None, :2] + (boxes[:, None, 2:] - boxes[:, None, :2]) * np.linspace(
            0, 1, self.pool_grid + 1,
        )[None, :, None]
        x, y = np.moveaxis(np.rint(edges * self.size).astype(np.intp), -1, 0)
        # Adjacent cells share corners. Gather each integral-grid position once.
        grid = self.integral[y[:, :, None], x[:, None, :]]
        pooled = grid[:, 1:, 1:].copy()
        pooled -= grid[:, :-1, 1:]
        pooled -= grid[:, 1:, :-1]
        pooled += grid[:, :-1, :-1]
        area = np.diff(y)[:, :, None] * np.diff(x)[:, None, :]
        np.divide(pooled, np.maximum(area, 1)[..., None], out=pooled)
        return pooled.reshape(len(boxes), self.feature_width)


class FineChannelMap(ChannelMap):
    """Preserve finer spatial detail and normalize gradients by local strength."""

    pool_grid = 8
    feature_width = pool_grid**2 * CHANNELS
    gradient_normalization = 11


@dataclass(frozen=True)
class WindowGrid:
    width: int
    height: int
    box_width: int
    box_height: int

    @property
    def columns(self):
        return (self.width - self.box_width) // DIRECT_STRIDE + 1

    @property
    def rows(self):
        return (self.height - self.box_height) // DIRECT_STRIDE + 1

    def boxes(self, x, y):
        left, top = x * DIRECT_STRIDE, y * DIRECT_STRIDE
        return np.column_stack((left, top, left + self.box_width, top + self.box_height)) / (
            self.width, self.height, self.width, self.height,
        )

    def all_boxes(self):
        y, x = np.indices((self.rows, self.columns)).reshape(2, -1)
        return self.boxes(x, y)

    def nearby_boxes(self, center):
        x = (center[0] * self.width - self.box_width / 2) / DIRECT_STRIDE
        y = (center[1] * self.height - self.box_height / 2) / DIRECT_STRIDE
        xs = np.clip(round(x) + np.arange(-1, 2), 0, self.columns - 1)
        ys = np.clip(round(y) + np.arange(-1, 2), 0, self.rows - 1)
        return self.boxes(np.tile(xs, len(ys)), np.repeat(ys, len(xs)))


def grids(size):
    width, height = size
    while min(width, height) >= WINDOW_SIZE:
        for box_width, box_height in TEMPLATES:
            if box_width <= width and box_height <= height:
                yield WindowGrid(width, height, box_width, box_height)
        width, height = int(width / PYRAMID_SCALE), int(height / PYRAMID_SCALE)


def ranked_nms(boxes, margins, threshold, limit):
    order = np.argsort(-margins, kind="stable")
    kept = []
    for index in order:
        if not kept or np.all(ious_for_boxes(boxes[kept], boxes[index]) <= threshold):
            kept.append(index)
            if len(kept) == limit:
                break
    return np.asarray(kept, dtype=np.intp)


def scan_rectangles(photo, channels, detector):
    """Score every half-stride window, then apply all trees to each grid's strongest windows."""
    boxes, margins = [], []
    rounds = min(PRESCREEN_ROUNDS, detector.num_boosted_rounds())
    for grid in grids(photo.size):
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


def sampled_windows(size, truth, rng):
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


def detector_samples(photos, start, rows, *, channel_map=ChannelMap):
    features, labels, owners = [], [], []
    for index, row in enumerate(rows, start=start):
        with Image.open(image_path(photos, row)) as photo:
            truth = truth_corners(np.asarray(row.box))
            boxes, target = sampled_windows(photo.size, truth, np.random.default_rng(SEED + index))
            if len(boxes):
                features.append(channel_map(photo).features(boxes))
                labels.append(target)
                owners.append(np.full(len(boxes), index, dtype=np.int32))
    return {
        "features": np.concatenate(features) if features else np.empty((0, channel_map.feature_width), dtype=np.float32),
        "labels": np.concatenate(labels) if labels else np.empty(0, dtype=np.int8),
        "owners": np.concatenate(owners) if owners else np.empty(0, dtype=np.int32),
    }


def mined_samples(photos, model_index, detector, _start, rows, *, channel_map=ChannelMap):
    features = []
    for row in rows:
        with Image.open(image_path(photos, row)) as photo:
            truth = truth_corners(np.asarray(row.box))
            channels = channel_map(photo)
            boxes, scores = scan_rectangles(photo, channels, detector)
            background = (ious_for_boxes(boxes, truth) <= 0.4) & (scores > 0)
            selected = ranked_nms(boxes[background], scores[background], 0.3, 8)
            if len(selected):
                features.append(channels.features(boxes[background][selected]))
    matrix = np.concatenate(features) if features else np.empty((0, channel_map.feature_width), dtype=np.float32)
    return {
        "features": matrix, "labels": np.zeros(len(matrix), dtype=np.int8),
        "models": np.full(len(matrix), model_index, dtype=np.int8),
    }
