"""Stage 3 (Appearance Verifier): full-resolution crop scoring with HOG, pixels, and skin/color cues."""

import numpy as np
from PIL import Image, ImageOps
from skimage.feature import hog
from xgboost import XGBRegressor

from ..shared.data import normalized_box_to_pixels

APPEARANCE_SIZE = 64
PIXEL_SIZE = 28
COLOR_GRID = 4


def _crop_features(crop: Image.Image) -> np.ndarray:
    """Extract 28x28 grayscale + 64x64 HOG + 4x4 YCbCr/HSV skin-color features."""
    rgb_64 = ImageOps.pad(crop, (APPEARANCE_SIZE, APPEARANCE_SIZE), Image.Resampling.BILINEAR, color=0)
    gray_64 = rgb_64.convert("L")
    gray_28 = gray_64.resize((PIXEL_SIZE, PIXEL_SIZE), Image.Resampling.BILINEAR)

    pixels = np.asarray(gray_28, dtype=np.float32).reshape(-1) / 255.0
    hog_vec = hog(
        np.asarray(gray_64, dtype=np.float32),
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        transform_sqrt=True,
    ).astype(np.float32)

    ycbcr = np.asarray(rgb_64.convert("YCbCr"), dtype=np.float32)
    hsv = np.asarray(rgb_64.convert("HSV"), dtype=np.float32) / 255.0
    cb = ycbcr[:, :, 1]
    cr = ycbcr[:, :, 2]
    skin = ((cb >= 77.0) & (cb <= 127.0) & (cr >= 133.0) & (cr <= 173.0)).astype(np.float32)

    # Reshape 64x64 into (4, 16, 4, 16) blocks to pool mean/std of color & skin fraction
    cell = APPEARANCE_SIZE // COLOR_GRID
    color_maps = np.dstack((cb / 255.0, cr / 255.0, hsv[:, :, 0], hsv[:, :, 1]))
    color_blocks = color_maps.reshape(COLOR_GRID, cell, COLOR_GRID, cell, 4).transpose(0, 2, 1, 3, 4)
    color_mean = color_blocks.mean(axis=(2, 3)).reshape(-1)
    color_std = color_blocks.std(axis=(2, 3)).reshape(-1)
    skin_blocks = skin.reshape(COLOR_GRID, cell, COLOR_GRID, cell).transpose(0, 2, 1, 3)
    skin_frac = skin_blocks.mean(axis=(2, 3)).reshape(-1)

    return np.concatenate((pixels, hog_vec, color_mean, color_std, skin_frac)).astype(np.float32)


def crop_appearance(image: Image.Image, boxes: np.ndarray) -> np.ndarray:
    """Extract full-resolution appearance features for each normalized (l, t, r, b) box."""
    if not len(boxes):
        return np.empty((0, 0), dtype=np.float32)
    return np.stack([
        _crop_features(image.crop(normalized_box_to_pixels((left, top, right - left, bottom - top), image.size)))
        for left, top, right, bottom in boxes
    ])


def fit_verifier(
    x_app: np.ndarray, y_app: np.ndarray, workers: int, *, seed: int = 42
) -> XGBRegressor:
    """Train an XGBRegressor to predict crop IoU with the ground-truth hand box."""
    verifier = XGBRegressor(
        n_estimators=1200, max_depth=8, learning_rate=0.04, subsample=0.8,
        colsample_bytree=0.45, max_bin=64, tree_method="hist", n_jobs=workers, random_state=seed,
    )
    verifier.fit(x_app, y_app)
    return verifier
