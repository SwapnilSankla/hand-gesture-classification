"""Run the two trained models on one full image."""

from pathlib import Path
from time import perf_counter
from typing import TypedDict

import joblib
from PIL import Image

from .shared.data import normalized_box_to_pixels
from .track_a.geometry import box_to_xywh
from .track_a.predict_track_a import predict_hand
from .track_b.predict_track_b import predict_gesture


class Timing(TypedDict):
    detection: float
    classification: float
    total: float


class Prediction(TypedDict):
    """JSON response with normalized box corners and timings in milliseconds."""

    box: list[float] | None
    gesture: str | None
    timing_ms: Timing


class HandGesturePipeline:
    """Load each artifact once and classify the crop selected by Track A."""

    def __init__(self, track_a_path: Path, track_b_path: Path) -> None:
        self.track_a_model = joblib.load(track_a_path)
        self.track_b_model = joblib.load(track_b_path, mmap_mode="r")

    def predict(self, image: Image.Image) -> Prediction:
        started = perf_counter()
        box = predict_hand(image, self.track_a_model)
        detected = perf_counter()
        gesture = None
        classification_ms = 0.0
        if box is not None:
            bounds = normalized_box_to_pixels(box_to_xywh(box), image.size)
            gesture = predict_gesture(image.crop(bounds), self.track_b_model)
            classification_ms = (perf_counter() - detected) * 1000
        return {
            "box": [round(value, 5) for value in box] if box is not None else None,
            "gesture": gesture,
            "timing_ms": {
                "detection": round((detected - started) * 1000, 2),
                "classification": round(classification_ms, 2),
                "total": round((perf_counter() - started) * 1000, 2),
            },
        }
