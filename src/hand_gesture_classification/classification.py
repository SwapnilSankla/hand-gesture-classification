"""Feature extraction for the Track B gesture classifier."""

import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageOps
from skimage.feature import hog


def grayscale_crop(hand_crop: Image.Image, size: int = 28) -> Image.Image:
    """Fit and pad a hand crop, then prepare it at the requested resolution."""
    square = ImageOps.pad(hand_crop, (64, 64), Image.Resampling.BILINEAR, color=0)
    return square.convert("L").resize((size, size), Image.Resampling.BILINEAR)


def grayscale_pixels(grayscale: Image.Image) -> NDArray[np.float32]:
    return np.asarray(grayscale, dtype=np.float32).reshape(-1) / 255


def pixel_features(hand_crop: Image.Image) -> NDArray[np.float32]:
    """Return 784 grayscale pixel values scaled to [0, 1]."""
    return grayscale_pixels(grayscale_crop(hand_crop))


def hog_features(grayscale: Image.Image, cell_size: int = 7) -> NDArray[np.float32]:
    """Describe edge directions in overlapping blocks of square cells."""
    return hog(
        np.asarray(grayscale, dtype=np.float32),
        orientations=9,
        pixels_per_cell=(cell_size, cell_size),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
    )


def pixel_hog_features(hand_crop: Image.Image) -> NDArray[np.float32]:
    """Return the 784 pixel values followed by the 324 HOG values."""
    grayscale = grayscale_crop(hand_crop)
    return np.concatenate((grayscale_pixels(grayscale), hog_features(grayscale)))


def pixel_hog64_features(
    hand_crop: Image.Image, *, angle: float = 0.0, shift: tuple[int, int] = (0, 0)
) -> NDArray[np.float32]:
    """Combine 28 × 28 pixels with HOG from an 8 × 8 grid on a 64 × 64 crop."""
    grayscale_64 = grayscale_crop(hand_crop, size=64)
    if angle or shift != (0, 0):
        grayscale_64 = grayscale_64.rotate(angle, Image.Resampling.BILINEAR, translate=shift, fillcolor=0)
    grayscale_28 = grayscale_64.resize((28, 28), Image.Resampling.BILINEAR)
    return np.concatenate((grayscale_pixels(grayscale_28), hog_features(grayscale_64, cell_size=8)))
