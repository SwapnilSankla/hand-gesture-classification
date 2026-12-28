"""Box geometry, sliding-window grids, and NMS helpers for Track A."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..shared.data import HandAnnotation

type Box = tuple[float, float, float, float]

DIRECT_STRIDE = 8
WINDOW_SIZE = 64
PYRAMID_SCALE = 1.25
TOP_K = 100
NMS_IOU = 0.65
RATIOS = (0.5, 0.67, 1.0, 1.5, 2.0)
TEMPLATES = tuple(
    (round(WINDOW_SIZE * np.sqrt(ratio)), round(WINDOW_SIZE / np.sqrt(ratio))) for ratio in RATIOS
)


def clip_box(corners: np.ndarray) -> Box | None:
    """Clip normalized corners to the image and reject empty or nonfinite boxes."""
    if not np.isfinite(corners).all():
        return None
    left, top, right, bottom = map(float, np.clip(corners, 0, 1))
    if left >= right or top >= bottom:
        return None
    return left, top, right, bottom


def box_to_xywh(box: Box) -> Box:
    """Convert normalized corners to the annotation and submission format."""
    left, top, right, bottom = box
    return left, top, right - left, bottom - top


def truth_corners(box: np.ndarray) -> np.ndarray:
    """Convert normalized (x, y, w, h) box to (left, top, right, bottom) corners."""
    return np.array([box[0], box[1], box[0] + box[2], box[1] + box[3]], dtype=np.float64)


def image_path(images: Path, row: HandAnnotation) -> Path:
    """Resolve the JPEG path for a training annotation row."""
    return images / f"{row.image_id}.jpg"


def ious_for_boxes(boxes: np.ndarray, truth: np.ndarray) -> np.ndarray:
    """Compute IoU between an (N, 4) array of corner boxes and a reference box."""
    overlap = np.maximum(
        0, np.minimum(boxes[:, 2:], truth[..., 2:]) - np.maximum(boxes[:, :2], truth[..., :2])
    )
    intersection = overlap.prod(axis=1)
    union = (
        (boxes[:, 2:] - boxes[:, :2]).prod(axis=1)
        + (truth[..., 2:] - truth[..., :2]).prod(axis=-1)
        - intersection
    )
    return intersection / union


def ranked_nms(boxes: np.ndarray, margins: np.ndarray, threshold: float, limit: int) -> np.ndarray:
    """Return indices of top-scoring non-overlapping boxes up to `limit`."""
    order = np.argsort(-margins, kind="stable")
    kept: list[int] = []
    for index in order:
        if not kept or np.all(ious_for_boxes(boxes[kept], boxes[index]) <= threshold):
            kept.append(int(index))
            if len(kept) == limit:
                break
    return np.asarray(kept, dtype=np.intp)


@dataclass(frozen=True)
class WindowGrid:
    """Stride-aligned sliding-window grid for a single pyramid level and aspect template."""

    width: int
    height: int
    box_width: int
    box_height: int

    @property
    def columns(self) -> int:
        return (self.width - self.box_width) // DIRECT_STRIDE + 1

    @property
    def rows(self) -> int:
        return (self.height - self.box_height) // DIRECT_STRIDE + 1

    def boxes(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        left, top = x * DIRECT_STRIDE, y * DIRECT_STRIDE
        return np.column_stack((left, top, left + self.box_width, top + self.box_height)) / (
            self.width, self.height, self.width, self.height,
        )

    def all_boxes(self) -> np.ndarray:
        y, x = np.indices((self.rows, self.columns)).reshape(2, -1)
        return self.boxes(x, y)

    def nearby_boxes(self, center: np.ndarray) -> np.ndarray:
        x = (center[0] * self.width - self.box_width / 2) / DIRECT_STRIDE
        y = (center[1] * self.height - self.box_height / 2) / DIRECT_STRIDE
        xs = np.clip(round(x) + np.arange(-1, 2), 0, self.columns - 1)
        ys = np.clip(round(y) + np.arange(-1, 2), 0, self.rows - 1)
        return self.boxes(np.tile(xs, len(ys)), np.repeat(ys, len(xs)))


def grids(size: tuple[int, int]):
    """Yield WindowGrid objects across the image pyramid and aspect-ratio templates."""
    width, height = size
    while min(width, height) >= WINDOW_SIZE:
        for box_width, box_height in TEMPLATES:
            if box_width <= width and box_height <= height:
                yield WindowGrid(width, height, box_width, box_height)
        width, height = int(width / PYRAMID_SCALE), int(height / PYRAMID_SCALE)
