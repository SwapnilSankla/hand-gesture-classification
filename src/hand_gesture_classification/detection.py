"""HOG windows and multiscale detection for Track A."""

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from heapq import nlargest
from math import ceil, floor
from random import Random

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from numpy.typing import NDArray
from PIL import Image
from skimage.feature import hog
from skimage.feature._hog import _hog_channel_gradient, _hoghistogram
from sklearn.svm import LinearSVC

type Box = tuple[float, float, float, float]
type PixelBox = tuple[int, int, int, int]

WINDOW_SIZE = 64
CELL_SIZE = 8
BLOCK_SIZE = 2
BLOCKS_PER_WINDOW = WINDOW_SIZE // CELL_SIZE - BLOCK_SIZE + 1
STRIDE = 16
PYRAMID_SCALE = 1.25


@dataclass(frozen=True)
class ScoredWindow:
    box: Box
    score: float
    features: NDArray[np.float32]


def box_iou(first: Box, second: Box) -> float:
    """Measure overlap between two (left, top, right, bottom) boxes.

    Both boxes must use the same coordinate system. Just touching along an
    edge has zero overlap, as does a box with zero area.
    """
    left_a, top_a, right_a, bottom_a = first
    left_b, top_b, right_b, bottom_b = second
    overlap_width = min(right_a, right_b) - max(left_a, left_b)
    overlap_height = min(bottom_a, bottom_b) - max(top_a, top_b)
    if overlap_width <= 0 or overlap_height <= 0:
        return 0.0

    intersection = overlap_width * overlap_height
    area_a = (right_a - left_a) * (bottom_a - top_a)
    area_b = (right_b - left_b) * (bottom_b - top_b)
    return intersection / (area_a + area_b - intersection)


def sample_training_windows(
    hand_box: PixelBox, image_size: tuple[int, int], rng: Random
) -> tuple[PixelBox, list[PixelBox]]:
    """Return a padded hand box and up to ten low-IoU background boxes.

    The hand box comes from the annotation and is already clipped to the
    image. The search is bounded because large hand boxes can leave too
    little room for background windows.
    """
    left, top, right, bottom = hand_box
    image_width, image_height = image_size
    margin_x = ceil(0.10 * (right - left))
    margin_y = ceil(0.10 * (bottom - top))
    positive = (
        max(0, left - margin_x),
        max(0, top - margin_y),
        min(image_width, right + margin_x),
        min(image_height, bottom + margin_y),
    )

    hand_side = max(right - left, bottom - top)
    max_side = min(image_size)
    negatives: list[PixelBox] = []
    for _ in range(500):
        side = min(max_side, max(1, round(hand_side * rng.uniform(0.5, 1.5))))
        x = rng.randrange(image_width - side + 1)
        y = rng.randrange(image_height - side + 1)
        candidate = (x, y, x + side, y + side)
        if box_iou(candidate, hand_box) < 0.1 and candidate not in negatives:
            negatives.append(candidate)
            if len(negatives) == 10:
                break
    return positive, negatives


def crop_detection_window(photo: Image.Image, box: PixelBox) -> Image.Image:
    """Prepare a grayscale window at the detector's fixed input size."""
    grayscale = photo.crop(box).convert("L")
    return grayscale.resize((WINDOW_SIZE, WINDOW_SIZE), Image.Resampling.BILINEAR)


def hog_blocks(grayscale: Image.Image) -> NDArray[np.float32]:
    """Compute HOG blocks using the same settings for training and scanning."""
    pixels = np.asarray(grayscale, dtype=np.float32)
    height, width = pixels.shape
    if min(height, width) < CELL_SIZE * BLOCK_SIZE:
        return hog(
            pixels, orientations=9, pixels_per_cell=(CELL_SIZE, CELL_SIZE),
            cells_per_block=(BLOCK_SIZE, BLOCK_SIZE), block_norm="L2-Hys", feature_vector=False,
        )
    rows, columns = height // CELL_SIZE, width // CELL_SIZE
    dy, dx = _hog_channel_gradient(pixels)
    histograms = np.zeros((rows, columns, 9), dtype=np.float64)
    _hoghistogram.hog_histograms(
        dx.astype(np.float64), dy.astype(np.float64), CELL_SIZE, CELL_SIZE,
        width, height, columns, rows, 9, histograms,
    )
    windows = sliding_window_view(histograms, (BLOCK_SIZE, BLOCK_SIZE), axis=(0, 1))
    grid = np.moveaxis(windows, (-2, -1), (2, 3))
    # These are scikit-image's L2-Hys operations with one contiguous row per block.
    blocks = np.ascontiguousarray(grid).reshape(-1, BLOCK_SIZE * BLOCK_SIZE * 9)
    blocks = np.minimum(blocks / np.sqrt(np.sum(blocks**2, axis=1, keepdims=True) + 1e-10), 0.2)
    blocks /= np.sqrt(np.sum(blocks**2, axis=1, keepdims=True) + 1e-10)
    return blocks.reshape(grid.shape).astype(np.float32)


def image_pyramid(photo: Image.Image) -> Iterator[Image.Image]:
    level = photo.convert("L")
    while min(level.size) >= WINDOW_SIZE:
        yield level
        next_size = (int(level.width / PYRAMID_SCALE), int(level.height / PYRAMID_SCALE))
        level = level.resize(next_size, Image.Resampling.BILINEAR)


def window_box(x: int, y: int, scale_x: float, scale_y: float) -> Box:
    """Map a 64 × 64 window from a pyramid level back to the original image."""
    return (x * scale_x, y * scale_y, (x + WINDOW_SIZE) * scale_x, (y + WINDOW_SIZE) * scale_y)


def nearby_grid_positions(center: float, level_size: int) -> range:
    """Return up to four valid stride-aligned window origins around a center."""
    nearest = floor((center - WINDOW_SIZE / 2) / STRIDE)
    first = max(0, nearest - 1)
    last = min((level_size - WINDOW_SIZE) // STRIDE, nearest + 2)
    return range(first * STRIDE, (last + 1) * STRIDE, STRIDE)


def aligned_hand_features(photo: Image.Image, truth: Box) -> list[NDArray[np.float32]]:
    """Get HOG from up to three actual scanner windows overlapping the hand."""
    return [window.features for window in aligned_hand_windows(photo, truth)]


def aligned_hand_windows(photo: Image.Image, truth: Box) -> list[ScoredWindow]:
    """Get up to three annotated positives on the actual scanner grid."""
    left, top, right, bottom = truth
    levels = list(image_pyramid(photo))
    candidates: list[tuple[float, int, int, int]] = []
    for index, level in enumerate(levels):
        scale_x, scale_y = photo.width / level.width, photo.height / level.height
        xs = nearby_grid_positions((left + right) / (2 * scale_x), level.width)
        ys = nearby_grid_positions((top + bottom) / (2 * scale_y), level.height)
        for y in ys:
            for x in xs:
                iou = box_iou(window_box(x, y, scale_x, scale_y), truth)
                if iou >= 0.5:
                    candidates.append((iou, index, x, y))

    vectors = []
    blocks_by_level: dict[int, NDArray[np.float32]] = {}
    for overlap, index, x, y in nlargest(3, candidates, key=lambda item: item[0]):
        if index not in blocks_by_level:
            blocks_by_level[index] = hog_blocks(levels[index])
        row, column = y // CELL_SIZE, x // CELL_SIZE
        blocks = blocks_by_level[index][row:row + BLOCKS_PER_WINDOW, column:column + BLOCKS_PER_WINDOW]
        level = levels[index]
        box = window_box(x, y, photo.width / level.width, photo.height / level.height)
        vectors.append(ScoredWindow(box, overlap, blocks.flatten()))
    return vectors


def scan_windows(
    photo: Image.Image, model: LinearSVC, *, best_per_scale: bool = False
) -> Iterator[ScoredWindow]:
    """Yield positive-margin windows, or the best window per scale at any margin."""
    for _, window in scan_windows_for_models(photo, (model,), best_per_scale=best_per_scale):
        yield window


def scan_windows_for_models(
    photo: Image.Image, models: tuple[LinearSVC, ...], *, best_per_scale: bool = False
) -> Iterator[tuple[int, ScoredWindow]]:
    """Reuse a photo's HOG maps when scoring it with several detectors."""
    width, height = photo.size
    parameters = [(model.coef_[0].astype(np.float32), np.float32(model.intercept_[0])) for model in models]

    for level in image_pyramid(photo):
        # Compute the HOG map once per scale so overlapping windows share blocks.
        features = scanner_hog(level)
        scale_x, scale_y = width / level.width, height / level.height
        for index, (weights, intercept) in enumerate(parameters):
            scores = np.einsum("ijk,k->ij", features, weights) + intercept
            if best_per_scale:
                locations = [np.unravel_index(scores.argmax(), scores.shape)]
            else:
                locations = np.argwhere(scores > 0)
            for row, column in locations:
                x, y = int(column) * STRIDE, int(row) * STRIDE
                box = window_box(x, y, scale_x, scale_y)
                yield index, ScoredWindow(box, float(scores[row, column]), features[row, column])


def scanner_hog(level: Image.Image) -> NDArray[np.float32]:
    step = STRIDE // CELL_SIZE
    blocks = hog_blocks(level)
    views = sliding_window_view(blocks, (BLOCKS_PER_WINDOW, BLOCKS_PER_WINDOW), axis=(0, 1))
    windows = np.moveaxis(views[::step, ::step], (-2, -1), (2, 3))
    return windows.reshape(*windows.shape[:2], -1)


def non_maximum_suppression(
    windows: Iterable[ScoredWindow], *, iou_threshold: float = 0.3, limit: int | None = None
) -> list[ScoredWindow]:
    """Keep higher-scoring windows and suppress nearby duplicates."""
    selected: list[ScoredWindow] = []
    for window in sorted(windows, key=lambda item: item.score, reverse=True):
        if all(box_iou(window.box, prior.box) <= iou_threshold for prior in selected):
            selected.append(window)
            if len(selected) == limit:
                break
    return selected


def detect_hands(photo: Image.Image, model: LinearSVC) -> list[ScoredWindow]:
    """Return scored hand locations after suppressing overlapping windows."""
    return non_maximum_suppression(scan_windows(photo, model))
