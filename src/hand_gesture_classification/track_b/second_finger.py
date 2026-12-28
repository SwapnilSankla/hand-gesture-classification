"""Describe evidence for two separated, extended fingers in an annotated crop."""

import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates

WIDTH, HEIGHT = 48, 56
TILTS = (-0.30, 0.0, 0.30)
FINGER_HALF_WIDTHS = (2, 3, 5)
UPPER_BANDS = (slice(4, 22), slice(12, 33))
SEPARATIONS = (range(10, 16), range(16, 24), range(24, 33))


def _finger_ridges(colors: np.ndarray, tilt: float) -> np.ndarray:
    """Pair opposite horizontal colour edges along straight or tilted fingers."""
    y, x = np.indices(colors.shape[:2], dtype=np.float32)
    x = x + tilt * (y - HEIGHT / 2)
    warped = np.stack(
        [
            map_coordinates(channel, (y, x), order=1, mode="nearest")
            for channel in np.moveaxis(colors, -1, 0)
        ],
        axis=-1,
    )
    edges = np.gradient(warped, axis=1)
    ridges = np.zeros(colors.shape[:2], dtype=np.float32)
    for offset in FINGER_HALF_WIDTHS:
        opposite = -np.sum(edges[:, : -2 * offset] * edges[:, 2 * offset :], axis=-1)
        usable = (x[:, offset:-offset] - offset >= 1) & (
            x[:, offset:-offset] + offset < WIDTH - 1
        )
        response = np.sqrt(np.maximum(opposite, 0)) * usable
        center = ridges[:, offset:-offset]
        np.maximum(center, response, out=center)
    return ridges


def _pair_features(
    ridges: np.ndarray, separations: range
) -> tuple[float, float, float, float]:
    """Summarize two strong ridges at a given range of lateral separations."""
    strength = np.mean(ridges, axis=0)
    best = first = second = 0
    weaker = 0.0
    for distance in separations:
        pairs = np.minimum(strength[:-distance], strength[distance:])
        index = int(pairs.argmax())
        if pairs[index] > weaker:
            best, first, second = distance, index, index + distance
            weaker = float(pairs[index])

    if not best:
        return (0.0, 0.0, 0.0, 0.0)
    stronger = float(max(strength[first], strength[second]))
    simultaneous = float(np.minimum(ridges[:, first], ridges[:, second]).mean())
    return weaker, stronger, simultaneous, best / WIDTH


def second_finger_features(crop: Image.Image) -> np.ndarray:
    """Measure separated fingertip ridges at several tilts and heights."""
    # Use crop-relative separation and no padding, which would add artificial edges.
    image = crop.convert("YCbCr").resize((WIDTH, HEIGHT), Image.Resampling.BILINEAR)
    colors = np.asarray(image, dtype=np.float32) / 255
    values = []
    for tilt in TILTS:
        ridges = _finger_ridges(colors, tilt)
        for band in UPPER_BANDS:
            for separations in SEPARATIONS:
                values.extend(_pair_features(ridges[band], separations))
    return np.asarray(values, dtype=np.float32)
