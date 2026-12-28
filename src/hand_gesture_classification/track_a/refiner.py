"""Stage 2 (Box Refiner): 4-edge bounding-box regression using tight, context, and boundary-strip features."""

import numpy as np
from xgboost import XGBRegressor

from .channel_map import ChannelMap

MAX_EDGE_SHIFT = 0.25
STRIP_FRACTION = 0.15


def _edge_strip_features(channels: ChannelMap, boxes: np.ndarray, sizes: np.ndarray) -> np.ndarray:
    """Pool 1x1 channel averages just inside and just outside each of the 4 box edges."""
    left, top, right, bottom = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    dw = np.maximum(sizes[:, 0], 1e-6) * STRIP_FRACTION
    dh = np.maximum(sizes[:, 1], 1e-6) * STRIP_FRACTION

    strips = [
        np.column_stack((left, top, np.minimum(left + dw, right), bottom)),  # inner left
        np.column_stack((left - dw, top, left, bottom)),                 # outer left
        np.column_stack((np.maximum(right - dw, left), top, right, bottom)),  # inner right
        np.column_stack((right, top, right + dw, bottom)),                 # outer right
        np.column_stack((left, top, right, np.minimum(top + dh, bottom))),  # inner top
        np.column_stack((left, top - dh, right, top)),                 # outer top
        np.column_stack((left, np.maximum(bottom - dh, top), right, bottom)),  # inner bottom
        np.column_stack((left, bottom, right, bottom + dh)),                 # outer bottom
    ]
    return np.hstack([channels.mean_features(strip) for strip in strips])


def box_features(channels: ChannelMap, boxes: np.ndarray, margins: np.ndarray) -> np.ndarray:
    """Tight + 2x context + 4-edge strip ChannelMap features + box geometry & detector margin."""
    centers = (boxes[:, :2] + boxes[:, 2:]) / 2
    sizes = boxes[:, 2:] - boxes[:, :2]
    context_boxes = np.clip(np.hstack((centers - sizes, centers + sizes)), 0.0, 1.0)
    tight = channels.features(boxes)
    context = channels.features(context_boxes)
    strips = _edge_strip_features(channels, boxes, sizes)
    w = np.maximum(sizes[:, 0:1], 1e-6)
    h = np.maximum(sizes[:, 1:2], 1e-6)
    return np.hstack((tight, context, strips, boxes, w, h, w / h, margins[:, None])).astype(np.float32)


def _apply_stage(
    boxes: np.ndarray, feats: np.ndarray, stage_refiners: list[XGBRegressor], max_shift: float
) -> np.ndarray:
    w = np.maximum(boxes[:, 2] - boxes[:, 0], 1e-6)
    h = np.maximum(boxes[:, 3] - boxes[:, 1], 1e-6)
    scales = np.column_stack((w, h, w, h))
    deltas = np.column_stack([
        np.clip(m.predict(feats), -max_shift, max_shift) for m in stage_refiners
    ])
    refined = boxes + deltas * scales
    refined[:, :2] = np.clip(refined[:, :2], 0.0, 1.0)
    refined[:, 2:] = np.clip(refined[:, 2:], refined[:, :2] + 1e-4, 1.0)
    return refined


def apply_refiner(
    boxes: np.ndarray,
    channels: ChannelMap,
    margins: np.ndarray,
    refiners: list[XGBRegressor] | tuple[list[XGBRegressor], list[XGBRegressor]],
) -> np.ndarray:
    """Apply 1-stage or 2-stage iterative edge refinement to candidate boxes."""
    if isinstance(refiners, tuple):
        stage1, stage2 = refiners
        refined = _apply_stage(boxes, box_features(channels, boxes, margins), stage1, MAX_EDGE_SHIFT)
        return _apply_stage(refined, box_features(channels, refined, margins), stage2, MAX_EDGE_SHIFT)
    return _apply_stage(boxes, box_features(channels, boxes, margins), refiners, MAX_EDGE_SHIFT)


def fit_refiners(
    x_ref: np.ndarray, y_ref: np.ndarray, workers: int, *, seed: int = 42
) -> list[XGBRegressor]:
    """Fit 4 independent XGBRegressors for (left, top, right, bottom) edge offsets."""
    refiners: list[XGBRegressor] = []
    for edge in range(4):
        model = XGBRegressor(
            n_estimators=250, max_depth=6, learning_rate=0.05, subsample=0.8,
            tree_method="hist", n_jobs=workers, random_state=seed + edge,
        )
        model.fit(x_ref, y_ref[:, edge])
        refiners.append(model)
    return refiners
