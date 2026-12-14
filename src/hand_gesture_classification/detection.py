"""Box geometry and training windows for the Track A hand detector."""

from math import ceil
from random import Random

from PIL import Image

type Box = tuple[float, float, float, float]
type PixelBox = tuple[int, int, int, int]

WINDOW_SIZE = 64


def box_iou(first: Box, second: Box) -> float:
    """Measure overlap between two (left, top, right, bottom) boxes.

    Both boxes must use the same coordinate system. Just touching along an
    edge has zero overlap, as does a box with zero area.
    """
    left_a, top_a, right_a, bottom_a = first
    left_b, top_b, right_b, bottom_b = second
    overlap_width = min(right_a, right_b) - max(left_a, left_b)
    overlap_height = min(bottom_a, bottom_b) - max(top_a, top_b)
    if overlap_width <= 0 or overlap_height <= 0:
        return 0.0

    intersection = overlap_width * overlap_height
    area_a = (right_a - left_a) * (bottom_a - top_a)
    area_b = (right_b - left_b) * (bottom_b - top_b)
    return intersection / (area_a + area_b - intersection)


def sample_training_windows(
    hand_box: PixelBox, image_size: tuple[int, int], rng: Random
) -> tuple[PixelBox, list[PixelBox]]:
    """Return a padded hand box and up to ten low-IoU background boxes.

    The hand box comes from the annotation and is already clipped to the
    image. The search is bounded because large hand boxes can leave too
    little room for background windows.
    """
    left, top, right, bottom = hand_box
    image_width, image_height = image_size
    margin_x = ceil(0.10 * (right - left))
    margin_y = ceil(0.10 * (bottom - top))
    positive = (
        max(0, left - margin_x),
        max(0, top - margin_y),
        min(image_width, right + margin_x),
        min(image_height, bottom + margin_y),
    )

    hand_side = max(right - left, bottom - top)
    max_side = min(image_size)
    negatives: list[PixelBox] = []
    for _ in range(500):
        side = min(max_side, max(1, round(hand_side * rng.uniform(0.5, 1.5))))
        x = rng.randrange(image_width - side + 1)
        y = rng.randrange(image_height - side + 1)
        candidate = (x, y, x + side, y + side)
        if box_iou(candidate, hand_box) < 0.1 and candidate not in negatives:
            negatives.append(candidate)
            if len(negatives) == 10:
                break
    return positive, negatives


def crop_detection_window(photo: Image.Image, box: PixelBox) -> Image.Image:
    """Prepare a grayscale window at the detector's fixed input size."""
    grayscale = photo.crop(box).convert("L")
    return grayscale.resize((WINDOW_SIZE, WINDOW_SIZE), Image.Resampling.BILINEAR)
