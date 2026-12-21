"""Measure local hand-colour likelihood on both sides of candidate boundaries."""

import numpy as np
from PIL import Image
from scipy.special import expit


def box_average(integral, boxes):
    height, width = np.asarray(integral.shape) - 1
    scaled = np.rint(np.clip(boxes, 0, 1) * (width, height, width, height)).astype(np.intp)
    left, top, right, bottom = scaled.T
    area = (right - left) * (bottom - top)
    total = integral[bottom, right] - integral[top, right] - integral[bottom, left] + integral[top, left]
    return np.divide(total, area, out=np.zeros_like(total), where=area > 0)


def neighbourhood_masks(shape, reference):
    height, width = shape
    y, x = np.ogrid[:height, :width]
    center = (reference[:2] + reference[2:]) / 2
    half = (reference[2:] - reference[:2]) / 2
    dx = np.abs((x + 0.5) / width - center[0]) / max(half[0], 1 / width)
    dy = np.abs((y + 0.5) / height - center[1]) / max(half[1], 1 / height)
    distance = np.maximum(dx, dy)
    return distance <= 0.5, (distance > 1.0) & (distance <= 1.6)


def colour_distance(chroma, mask):
    sample = chroma[mask]
    center = np.median(sample, axis=0)
    # A variance floor keeps nearly constant patches from dominating the likelihood.
    scale = np.maximum(1.48 * np.median(np.abs(sample - center), axis=0), 0.025)
    return (((chroma - center) / scale) ** 2).sum(axis=-1)


def boundary_features(photo, boxes, reference):
    colour = photo.convert("YCbCr")
    colour.thumbnail((192, 192), Image.Resampling.BILINEAR)
    chroma = np.asarray(colour, dtype=np.float32)[..., 1:] / 255.0
    inside, ring = neighbourhood_masks(chroma.shape[:2], reference)
    if inside.sum() < 4 or ring.sum() < 4:
        return np.zeros((len(boxes), 14), dtype=np.float32)
    foreground = colour_distance(chroma, inside)
    background = colour_distance(chroma, ring)
    likelihood = expit(np.clip((background - foreground) / 2, -12, 12))
    reliability = likelihood[inside].mean() - likelihood[ring].mean()
    integral = np.pad(likelihood.cumsum(axis=0, dtype=np.float64).cumsum(axis=1), ((1, 0), (1, 0)))

    left, top, right, bottom = boxes.T
    dx, dy = 0.12 * (right - left), 0.12 * (bottom - top)
    inner = (
        (left, top + dy, left + dx, bottom - dy), (left + dx, top, right - dx, top + dy),
        (right - dx, top + dy, right, bottom - dy), (left + dx, bottom - dy, right - dx, bottom),
    )
    outer = (
        (left - dx, top + dy, left, bottom - dy), (left + dx, top - dy, right - dx, top),
        (right, top + dy, right + dx, bottom - dy), (left + dx, bottom, right - dx, bottom + dy),
    )
    inside_edges = np.column_stack([box_average(integral, np.column_stack(side)) for side in inner])
    outside_edges = np.column_stack([box_average(integral, np.column_stack(side)) for side in outer])
    return np.column_stack((
        inside_edges, outside_edges, inside_edges - outside_edges, box_average(integral, boxes),
        np.full(len(boxes), reliability),
    )).astype(np.float32)
