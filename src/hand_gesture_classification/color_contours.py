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


@dataclass(frozen=True)
class ContourSettings:
    color_rule: str = "ycbcr"
    opening_radius: int = 1
    closing_radius: int = 3
    min_area_fraction: float = 0.0005
    padding_fraction: float = 0.0
    use_contour_shape: bool = True


YCBCR_LIMITS = {
    "ycbcr": (75, 135, 132, 180),
    "ycbcr-wide": (68, 142, 129, 183),
    "ycbcr-tight": (80, 125, 135, 174),
}


def segmented_mask(photo: Image.Image, settings: ContourSettings) -> np.ndarray:
    """Threshold colour at a fixed working scale and clean the binary mask."""
    rule = settings.color_rule
    mode = "YCbCr" if rule in YCBCR_LIMITS else rule.upper()
    scaled = photo.convert(mode)
    scaled.thumbnail((384, 384), Image.Resampling.BILINEAR)
    first, second, third = np.moveaxis(np.asarray(scaled, dtype=np.int16), -1, 0)
    if rule in YCBCR_LIMITS:
        cb_min, cb_max, cr_min, cr_max = YCBCR_LIMITS[rule]
        mask = (first >= 30) & (second >= cb_min) & (second <= cb_max) & (third >= cr_min) & (third <= cr_max)
    elif rule == "rgb":
        red, green, blue = first, second, third
        mask = (red >= 45) & (green >= 30) & (blue >= 15) & (red - green >= 8) & (red - blue >= 12)
    else:
        hue, saturation, value = first, second, third
        mask = ((hue <= 30) | (hue >= 245)) & (saturation >= 35) & (saturation <= 210) & (value >= 35)
    if settings.opening_radius:
        mask = opening(mask, disk(settings.opening_radius), mode="ignore")
    if settings.closing_radius:
        mask = closing(mask, disk(settings.closing_radius), mode="ignore")
    return mask


def contour_candidates(photo: Image.Image, settings: ContourSettings = ContourSettings()) -> list[ContourCandidate]:
    """Extract candidate boxes in the original photo's pixel coordinates."""
    return contours_from_mask(segmented_mask(photo, settings), photo.size, settings)


def contours_from_mask(mask: np.ndarray, image_size: tuple[int, int], settings: ContourSettings) -> list[ContourCandidate]:
    height, width = mask.shape
    scale_x, scale_y = image_size[0] / width, image_size[1] / height

    candidates = []
    for region in regionprops(label(mask, connectivity=2)):
        area_fraction = region.area / (width * height)
        if not settings.min_area_fraction <= area_fraction <= 0.35:
            continue
        top, left, bottom, right = region.bbox
        box_width, box_height = right - left, bottom - top
        features = (
            (left + right) / (2 * width),
            (top + bottom) / (2 * height),
            box_width / width,
            box_height / height,
            box_width / box_height,
            area_fraction,
            region.area / (box_width * box_height),
        )
        if settings.use_contour_shape:
            outline = max(find_contours(np.pad(region.image, 1), 0.5), key=len)
            perimeter = float(np.linalg.norm(np.diff(outline, axis=0), axis=1).sum())
            features += (4 * pi * region.area / perimeter**2,)
        margin_x = settings.padding_fraction * box_width
        margin_y = settings.padding_fraction * box_height
        box = (
            max(0, left - margin_x) * scale_x,
            max(0, top - margin_y) * scale_y,
            min(width, right + margin_x) * scale_x,
            min(height, bottom + margin_y) * scale_y,
        )
        candidates.append(ContourCandidate(box, features))
    return candidates


def candidate_colour_cues(photo: Image.Image, boxes: np.ndarray, settings: ContourSettings) -> np.ndarray:
    """Measure mask fill in each box and its surrounding band, plus best contour IoU."""
    mask = segmented_mask(photo, settings)
    height, width = mask.shape
    scale = np.asarray((width, height, width, height))
    integral = np.pad(mask.cumsum(axis=0).cumsum(axis=1), ((1, 0), (1, 0)))

    def mask_counts(regions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        pixels = np.clip(regions, 0, 1) * scale
        left, top = np.floor(pixels[:, :2]).astype(np.intp).T
        right, bottom = np.ceil(pixels[:, 2:]).astype(np.intp).T
        count = integral[bottom, right] - integral[top, right] - integral[bottom, left] + integral[top, left]
        return count, (right - left) * (bottom - top)

    inside, area = mask_counts(boxes)
    margin = (boxes[:, 2:] - boxes[:, :2]) * 0.20
    outer, outer_area = mask_counts(np.hstack((boxes[:, :2] - margin, boxes[:, 2:] + margin)))
    inner_fill = np.divide(inside, area, out=np.zeros(len(boxes)), where=area > 0)
    ring_area = outer_area - area
    ring_fill = np.divide(outer - inside, ring_area, out=np.zeros(len(boxes)), where=ring_area > 0)

    contour_overlap = np.zeros(len(boxes))
    candidates = contours_from_mask(mask, photo.size, settings)
    for candidate in candidates:
        contour = np.asarray(candidate.box) / (*photo.size, *photo.size)
        lo = np.maximum(boxes[:, :2], contour[:2])
        hi = np.minimum(boxes[:, 2:], contour[2:])
        intersection = np.maximum(hi - lo, 0).prod(axis=1)
        union = (boxes[:, 2:] - boxes[:, :2]).prod(axis=1) + np.prod(contour[2:] - contour[:2]) - intersection
        contour_overlap = np.maximum(contour_overlap, intersection / union)
    return np.column_stack((inner_fill, ring_fill, contour_overlap)).astype(np.float32)
