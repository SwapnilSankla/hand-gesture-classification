"""Feature extraction for the Track B gesture classifier."""

import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageOps


def pixel_features(hand_crop: Image.Image) -> NDArray[np.float32]:
    """Return 784 grayscale pixel values scaled to [0, 1]."""
    square = ImageOps.pad(hand_crop, (64, 64), Image.Resampling.BILINEAR, color=0)
    grayscale = square.convert("L").resize((28, 28), Image.Resampling.BILINEAR)
    return np.asarray(grayscale, dtype=np.float32).reshape(-1) / 255
