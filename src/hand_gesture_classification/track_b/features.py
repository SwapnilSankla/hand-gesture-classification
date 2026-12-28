"""Extract the same gesture features from annotated and detected hand crops."""

from pathlib import Path

from PIL import Image, ImageOps
import numpy as np
from numpy.typing import NDArray
from skimage.feature import hog

from ..shared.data import HandAnnotation, load_hand_crop
from .finger_spacing import SPACING_WIDTH, finger_spacing
from .second_finger import second_finger_features

PIXEL_SIZE = 28
HOG_IMAGE_SIZE = 128
HOG_CELL_SIZE = 8
HOG_BLOCK_SIZE = 2
HOG_ORIENTATIONS = 9

_HOG_BLOCKS_PER_SIDE = HOG_IMAGE_SIZE // HOG_CELL_SIZE - HOG_BLOCK_SIZE + 1
_SPACING_START = (
    PIXEL_SIZE**2 + _HOG_BLOCKS_PER_SIDE**2 * HOG_BLOCK_SIZE**2 * HOG_ORIENTATIONS
)
SPACING_FEATURES = slice(_SPACING_START, _SPACING_START + SPACING_WIDTH)


def extract_image_features(
    images_path: Path, annotations: list[HandAnnotation]
) -> NDArray[np.float32]:
    """Load annotated crops and extract their gesture features."""
    return np.stack(
        [
            gesture_features(load_hand_crop(images_path / f"{row.image_id}.jpg", row))
            for row in annotations
        ]
    )


def gesture_features(hand_cropped_image: Image.Image) -> NDArray[np.float32]:
    """Combine 28 × 28 pixels, HOG on a 128 × 128 crop, and finger geometry."""
    grayscaled_128 = _convert_image_to_greyscale(
        hand_cropped_image, size=HOG_IMAGE_SIZE
    )
    grayscaled_28 = grayscaled_128.resize(
        (PIXEL_SIZE, PIXEL_SIZE), Image.Resampling.BILINEAR
    )
    return np.concatenate(
        (
            _grayscale_pixels(grayscaled_28),
            _hog_features(grayscaled_128, cell_size=HOG_CELL_SIZE),
            finger_spacing(hand_cropped_image),
            second_finger_features(hand_cropped_image),
        )
    )


def _convert_image_to_greyscale(hand_crop_image: Image.Image, size: int) -> Image.Image:
    """Fit and pad a hand crop, then prepare it at the requested resolution."""
    # 1. Create a uniform size*size square
    square = ImageOps.pad(
        hand_crop_image, (size, size), Image.Resampling.BILINEAR, color=0
    )

    # 2. Convert image to grey scale
    return square.convert("L")


def _grayscale_pixels(grayscaled_image: Image.Image) -> NDArray[np.float32]:
    """Convert grayscaled image into 1D array of 784 element and scale the value to (0.0, 1.0) range"""
    # Convert 28*28 array into 1D array of 784 elements
    # Divide each value by 255 so that the grayscale are scaled to values between 0.0 and 1.0
    return np.asarray(grayscaled_image, dtype=np.float32).reshape(-1) / 255


def _hog_features(
    grayscaled_image: Image.Image, cell_size: int = 7
) -> NDArray[np.float32]:
    """Describe edge directions in overlapping blocks of square cells."""
    return hog(
        np.asarray(grayscaled_image, dtype=np.float32),
        orientations=HOG_ORIENTATIONS,
        pixels_per_cell=(cell_size, cell_size),
        cells_per_block=(HOG_BLOCK_SIZE, HOG_BLOCK_SIZE),
        block_norm="L2-Hys",
    )
