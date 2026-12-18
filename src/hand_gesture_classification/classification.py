"""Feature extraction for the Track B gesture classifier."""

import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageOps
from skimage.feature import hog


def grayscale_crop(hand_crop: Image.Image) -> Image.Image:
    """Prepare the shared 28 × 28 grayscale image for Track B."""
    square = ImageOps.pad(hand_crop, (64, 64), Image.Resampling.BILINEAR, color=0)
    return square.convert("L").resize((28, 28), Image.Resampling.BILINEAR)


def grayscale_pixels(grayscale: Image.Image) -> NDArray[np.float32]:
    return np.asarray(grayscale, dtype=np.float32).reshape(-1) / 255


def pixel_features(hand_crop: Image.Image) -> NDArray[np.float32]:
    """Return 784 grayscale pixel values scaled to [0, 1]."""
    return grayscale_pixels(grayscale_crop(hand_crop))


def hog_features(grayscale: Image.Image) -> NDArray[np.float32]:
    """Describe edge directions in four by four cells of a 28 × 28 crop."""
    return hog(
        np.asarray(grayscale, dtype=np.float32),
        orientations=9,
        pixels_per_cell=(7, 7),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
    )


def pixel_hog_features(hand_crop: Image.Image) -> NDArray[np.float32]:
    """Return the 784 pixel values followed by the 324 HOG values."""
    grayscale = grayscale_crop(hand_crop)
    return np.concatenate((grayscale_pixels(grayscale), hog_features(grayscale)))
