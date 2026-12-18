"""Propose hand boxes from color segmentation and contour geometry."""

from dataclasses import dataclass
from math import pi

import numpy as np
from PIL import Image
from skimage.measure import find_contours, label, regionprops
from skimage.morphology import closing, disk, opening

from .detection import Box


@dataclass(frozen=True)
class ContourCandidate:
    box: Box
    features: tuple[float, ...]


def contour_candidates(photo: Image.Image) -> list[ContourCandidate]:
    """Extract candidate boxes in the original photo's pixel coordinates."""
    scaled = photo.convert("YCbCr")
    scaled.thumbnail((384, 384), Image.Resampling.BILINEAR)
    width, height = scaled.size
    scale_x, scale_y = photo.width / width, photo.height / height
    luminance, cb, cr = np.moveaxis(np.asarray(scaled), -1, 0)
    # A fixed, broad chroma mask provides the candidates for the learned ranker.
    mask = (luminance >= 30) & (cb >= 75) & (cb <= 135) & (cr >= 132) & (cr <= 180)
    mask = opening(mask, disk(1), mode="ignore")
    mask = closing(mask, disk(3), mode="ignore")

    candidates = []
    for region in regionprops(label(mask, connectivity=2)):
        area_fraction = region.area / (width * height)
        if not 0.0005 <= area_fraction <= 0.35:
            continue
        top, left, bottom, right = region.bbox
        box_width, box_height = right - left, bottom - top
        outlines = find_contours(np.pad(region.image, 1), 0.5)
        outline = max(outlines, key=len)
        perimeter = float(np.linalg.norm(np.diff(outline, axis=0), axis=1).sum())
        compactness = 4 * pi * region.area / perimeter**2
        features = (
            (left + right) / (2 * width),
            (top + bottom) / (2 * height),
            box_width / width,
            box_height / height,
            box_width / box_height,
            area_fraction,
            region.area / (box_width * box_height),
            compactness,
        )
        box = (left * scale_x, top * scale_y, right * scale_x, bottom * scale_y)
        candidates.append(ContourCandidate(box, features))
    return candidates
