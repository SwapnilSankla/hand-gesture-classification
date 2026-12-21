"""Learn a dense hand-foreground score from box-only annotations."""

import numpy as np
from PIL import Image
from scipy.ndimage import uniform_filter
from scipy.stats import rankdata

from .compare_track_a_edge_refinement import truth_corners
from .track_a_challenger_colour import box_average, colour_distance, neighbourhood_masks
from .train_track_a import image_path
from .train_track_a_full import SEED


RESOLUTION = 192
STRIDE = 2
RADII = (2, 5, 11, 23)
FEATURES = 3 + len(RADII) * 13
POSITIVE_LIMIT = 24
NEGATIVE_LIMIT = 48


def neighbourhood_features(photo):
    image = photo.convert("YCbCr")
    image.thumbnail((RESOLUTION, RESOLUTION), Image.Resampling.BILINEAR)
    values = np.asarray(image, dtype=np.float32) / 255.0
    luminance = values[:, :, 0]
    if min(luminance.shape) < 2:
        return None, values
    dy, dx = np.gradient(luminance)
    magnitude = np.hypot(dx, dy)
    angles = np.minimum(5, ((np.arctan2(dy, dx) % np.pi) * (6 / np.pi)).astype(np.intp))
    directional = magnitude[..., None] * (angles[..., None] == np.arange(6))
    channels = np.dstack((values, luminance**2, magnitude, np.abs(dx), np.abs(dy), directional))
    features = [values[::STRIDE, ::STRIDE]]
    for radius in RADII:
        width = 2 * radius + 1
        local = uniform_filter(channels, size=(width, width, 1), mode="reflect")[::STRIDE, ::STRIDE].copy()
        local[..., 3] = np.sqrt(np.maximum(0.0, local[..., 3] - local[..., 0] ** 2))
        features.append(local)
    return np.concatenate(features, axis=-1), values


def sampling_masks(values, truth):
    chroma = values[..., 1:]
    center, ring = neighbourhood_masks(chroma.shape[:2], truth)
    if center.sum() < 4 or ring.sum() < 4:
        return None
    central_distance = colour_distance(chroma, center)
    ring_distance = colour_distance(chroma, ring)
    positive = center & (central_distance <= 6) & (ring_distance - central_distance >= 0.5)
    height, width = center.shape
    y, x = np.ogrid[:height, :width]
    center_x, center_y = (truth[:2] + truth[2:]) / 2
    margin_x, margin_y = 0.55 * (truth[2:] - truth[:2])
    outside = (np.abs((x + 0.5) / width - center_x) > margin_x) | (
        np.abs((y + 0.5) / height - center_y) > margin_y
    )
    hard = outside & (central_distance < 6)
    return tuple(mask[::STRIDE, ::STRIDE] for mask in (positive, outside, hard))


def patch_batch(photos, start, rows):
    features, labels, weights, owners = [], [], [], []
    for index, row in enumerate(rows, start=start):
        with Image.open(image_path(photos, row)) as photo:
            grid, values = neighbourhood_features(photo)
        if grid is None:
            continue
        masks = sampling_masks(values, truth_corners(np.asarray(row.box)))
        if masks is None:
            continue
        possible, background, hard = (np.flatnonzero(mask) for mask in masks)
        if not len(possible) or not len(background):
            continue
        rng = np.random.default_rng(SEED + index)
        foreground = rng.choice(possible, min(POSITIVE_LIMIT, len(possible)), replace=False)
        hard_examples = rng.choice(hard, min(NEGATIVE_LIMIT // 2, len(hard)), replace=False)
        ordinary = np.setdiff1d(background, hard_examples, assume_unique=True)
        extra = rng.choice(ordinary, min(NEGATIVE_LIMIT - len(hard_examples), len(ordinary)), replace=False)
        negative = np.r_[hard_examples, extra]
        patch_rows = grid.reshape(-1, FEATURES)
        features.append(patch_rows[np.r_[foreground, negative]])
        labels.append(np.r_[np.ones(len(foreground), dtype=np.int8), np.zeros(len(negative), dtype=np.int8)])
        weights.append(np.r_[np.full(len(foreground), 24 / len(foreground)),
                             np.full(len(negative), 24 / len(negative))])
        owners.append(np.full(len(foreground) + len(negative), index, dtype=np.int32))
    return {
        "features": np.concatenate(features) if features else np.empty((0, FEATURES), dtype=np.float32),
        "labels": np.concatenate(labels) if labels else np.empty(0, dtype=np.int8),
        "weights": np.concatenate(weights) if weights else np.empty(0),
        "owners": np.concatenate(owners) if owners else np.empty(0, dtype=np.int32),
        "contributing_photos": np.array([len(features)]),
    }


def proposal_foreground(photo, boxes, model):
    grid, _ = neighbourhood_features(photo)
    if grid is None:
        return np.zeros(len(boxes))
    probability = model.predict_proba(grid.reshape(-1, FEATURES))[:, 1].reshape(grid.shape[:2])
    foreground = np.clip((probability - 0.45) / 0.55, 0, 1)
    integral = np.pad(foreground.cumsum(axis=0).cumsum(axis=1), ((1, 0), (1, 0)))
    margin = 0.30 * (boxes[:, 2:] - boxes[:, :2])
    outer = np.column_stack((boxes[:, :2] - margin, boxes[:, 2:] + margin))
    height, width = foreground.shape

    def area(regions):
        scaled = np.rint(np.clip(regions, 0, 1) * (width, height, width, height))
        return (scaled[:, 2:] - scaled[:, :2]).prod(axis=1)

    inside_size = area(boxes)
    ring_size = area(outer) - inside_size
    fill = box_average(integral, boxes)
    mass = fill * inside_size
    ring_mass = box_average(integral, outer) * area(outer) - mass
    ring_fill = np.divide(ring_mass, ring_size, out=fill.copy(), where=ring_size > 0)
    overlap = np.divide(mass, inside_size + integral[-1, -1] - mass, out=np.zeros_like(mass),
                        where=inside_size > 0)
    rank = rankdata(fill - ring_fill, method="average") + rankdata(overlap, method="average")
    return (rank / 2 - 1) / max(1, len(boxes) - 1)
