"""Describe the spacing and location of opposite edges in a hand crop."""

import numpy as np
from PIL import Image, ImageOps

TILTS = (-0.5, 0.0, 0.5)
WIDTHS = (2, 4, 6, 8, 12, 16)
# Four rows by three columns, with two statistics per region.
SPACING_WIDTH = len(TILTS) * len(WIDTHS) * 4 * 3 * 2


def finger_spacing(crop: Image.Image) -> np.ndarray:
    """Measure opposite-edge responses by width, direction, and crop region."""
    square = ImageOps.pad(crop, (64, 64), Image.Resampling.BILINEAR, color=0)
    gray = np.asarray(square.convert("L"), dtype=np.float32) / 255
    dy, dx = np.gradient(gray)
    features = []
    for tilt in TILTS:
        edge = (dx + tilt * dy) / np.sqrt(1 + tilt**2)
        for width in WIDTHS:
            shift = round(width * tilt)
            first = edge[8:56, :-width]
            second = edge[8 + shift : 56 + shift, width:]
            opposite = np.sqrt(np.maximum(-first * second, 0))
            strength = (np.abs(first) + np.abs(second)) / 2

            # Assign a pair by its midpoint so the region stays fixed as width changes.
            boundaries = np.ceil(np.linspace(0, 64, 4) - width / 2).astype(int)
            boundaries = boundaries.clip(0, first.shape[1])
            for row in range(0, len(first), 12):
                for left, right in zip(boundaries[:-1], boundaries[1:], strict=True):
                    region = np.s_[row : row + 12, left:right]
                    matches = opposite[region]
                    features.extend(
                        (
                            matches.sum() / max(strength[region].sum(), 1e-6),
                            matches.mean(),
                        )
                    )
    return np.asarray(features, dtype=np.float32)
