"""Helpers for preparing annotated hand images."""

import csv
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from math import ceil, floor, isfinite
from pathlib import Path

from PIL import Image
from sklearn.model_selection import GroupShuffleSplit


@dataclass(frozen=True)
class HandAnnotation:
    image_id: str
    sign: str
    box: tuple[float, float, float, float]
    user_id: str


def read_annotations(csv_path: Path) -> Iterator[HandAnnotation]:
    """Read labeled training rows from the course CSV."""
    with csv_path.open(encoding="utf-8", newline="") as source:
        for row in csv.DictReader(source):
            yield HandAnnotation(
                image_id=row["image_id"],
                sign=row["sign"],
                box=(float(row["x"]), float(row["y"]), float(row["w"]), float(row["h"])),
                user_id=row["user_id"],
            )


def split_by_person(
    annotations: Sequence[HandAnnotation], *, test_size: float, seed: int
) -> tuple[list[HandAnnotation], list[HandAnnotation]]:
    """Hold out a fraction of people and keep all their photos together."""
    users = [row.user_id for row in annotations]
    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    train_indices, test_indices = next(splitter.split(annotations, groups=users))
    return (
        [annotations[index] for index in train_indices],
        [annotations[index] for index in test_indices],
    )


def normalized_box_to_pixels(
    box: tuple[float, float, float, float],
    image_size: tuple[int, int],
) -> tuple[int, int, int, int]:
    """Convert normalized (x, y, w, h) to integer crop bounds.

    The image size is (width, height). The returned bounds are
    (left, top, right, bottom), with right and bottom excluded from the crop.
    """
    x, y, width, height = box
    image_width, image_height = image_size
    if image_width <= 0 or image_height <= 0:
        raise ValueError("Image dimensions must be positive.")
    if not all(isfinite(value) for value in box) or width <= 0 or height <= 0:
        raise ValueError("Box coordinates must be finite and dimensions positive.")

    # Intersect with the image before rounding outward to whole pixels.
    left = max(0.0, x)
    top = max(0.0, y)
    right = min(1.0, x + width)
    bottom = min(1.0, y + height)
    if left >= right or top >= bottom:
        raise ValueError("Box must overlap the image.")

    return (
        floor(left * image_width),
        floor(top * image_height),
        ceil(right * image_width),
        ceil(bottom * image_height),
    )


def load_hand_crop(image_path: Path, annotation: HandAnnotation) -> Image.Image:
    """Open a training photo and extract the annotated hand as an RGB image."""
    with Image.open(image_path) as photo:
        bounds = normalized_box_to_pixels(annotation.box, photo.size)
        return photo.crop(bounds).convert("RGB")
