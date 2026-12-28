"""Predicts a hand location in the given image."""

import numpy as np
from PIL import Image

from .channel_map import ChannelMap
from .detector import scan_rectangles
from .geometry import NMS_IOU, TOP_K, Box, clip_box, ious_for_boxes, ranked_nms
from .ranker import ranking_features
from .refiner import apply_refiner
from .verifier import crop_appearance


def predict_hand(image: Image.Image, model: dict) -> Box | None:
    """Predict [left, top, right, bottom] in normalized [0, 1] coordinates."""
    rgb = image.convert("RGB")
    channels = ChannelMap(rgb)
    boxes, margins = scan_rectangles(rgb, channels, model["detector"])
    if not len(boxes):
        return None
    keep = ranked_nms(boxes, margins, NMS_IOU, TOP_K)
    boxes, margins = boxes[keep], margins[keep]
    refined = apply_refiner(boxes, channels, margins, model["refiners"])
    verify = np.clip(model["verifier"].predict(crop_appearance(rgb, refined)), 0.0, 1.0)

    if "ranker" in model and model["ranker"] is not None:
        scores = model["ranker"].predict(ranking_features(boxes, refined, margins, verify))
    else:
        scores = 0.25 * margins + model["verifier_weight"] * verify
    winner = int(np.argmax(scores))

    # Light weighted fusion only over tight near-duplicates (IoU >= 0.80)
    overlaps = ious_for_boxes(refined, refined[winner])
    neighbors = overlaps >= 0.80
    avg = np.average(refined[neighbors], axis=0, weights=overlaps[neighbors])
    return clip_box(refined[winner] + 0.25 * (avg - refined[winner]))
