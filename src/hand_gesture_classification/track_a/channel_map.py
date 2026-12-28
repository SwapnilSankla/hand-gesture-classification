"""Integral-image channel map shared by the Track A detector and refiner."""

import numpy as np
from PIL import Image
from scipy.ndimage import uniform_filter

CHANNEL_RESOLUTION = 384
CHANNELS = 10


class ChannelMap:
    """Integral maps for YCbCr, locally normalized gradient magnitude, and six unsigned orientations."""

    pool_grid = 8
    feature_width = pool_grid**2 * CHANNELS
    gradient_normalization = 11

    def __init__(self, image: Image.Image) -> None:
        colour = image.convert("YCbCr")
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

    def features(self, boxes: np.ndarray) -> np.ndarray:
        """Pool channel averages on a `pool_grid x pool_grid` grid for each normalized box."""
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

    def mean_features(self, boxes: np.ndarray) -> np.ndarray:
        """Pool 1x1 channel averages over each normalized (l, t, r, b) box."""
        clipped = np.clip(boxes, 0.0, 1.0)
        x = np.rint(clipped[:, [0, 2]] * self.size[0]).astype(np.intp)
        y = np.rint(clipped[:, [1, 3]] * self.size[1]).astype(np.intp)
        pooled = (
            self.integral[y[:, 1], x[:, 1]]
            - self.integral[y[:, 0], x[:, 1]]
            - self.integral[y[:, 1], x[:, 0]]
            + self.integral[y[:, 0], x[:, 0]]
        )
        area = np.maximum((y[:, 1] - y[:, 0]) * (x[:, 1] - x[:, 0]), 1)[:, None]
        return (pooled / area).astype(np.float32)
