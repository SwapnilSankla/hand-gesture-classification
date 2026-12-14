"""Shared box geometry for the Track A hand detector."""

type Box = tuple[float, float, float, float]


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
