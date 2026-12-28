"""End-to-end Track A (hand detection) + Track B (gesture classification) pipeline."""

from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
from PIL import Image

from hand_gesture_classification.shared.data import normalized_box_to_pixels
from hand_gesture_classification.shared.image_feature_extraction import pixel_hog64_features
from hand_gesture_classification.track_a.predict_track_a import predict_hand


class HandGesturePipeline:
    """Loads Track A and Track B models once and runs single-frame inference."""

    def __init__(self, track_a_path: Path, track_b_path: Path) -> None:
        self.track_a_model = joblib.load(track_a_path)
        self.track_b_model = joblib.load(track_b_path)

    def predict(self, image: Image.Image) -> dict:
        t0 = perf_counter()

        # 1. Track A: detect hand bounding box [left, top, right, bottom] in [0, 1]
        box = predict_hand(image, self.track_a_model)
        det_ms = (perf_counter() - t0) * 1000.0

        if box is None:
            total_ms = (perf_counter() - t0) * 1000.0
            return {
                "box": None,
                "gesture": None,
                "timing_ms": {
                    "detection": round(det_ms, 2),
                    "classification": 0.0,
                    "total": round(total_ms, 2),
                },
            }

        left, top, right, bottom = (float(np.clip(v, 0.0, 1.0)) for v in box)
        hand_box_bounds = normalized_box_to_pixels((left, top, right - left, bottom - top), image.size)

        # 2. Track B: extract features from hand image and classify gesture
        t1 = perf_counter()
        hand_image = image.crop(hand_box_bounds)
        features = pixel_hog64_features(hand_image)[None, :]
        gesture = str(self.track_b_model.predict(features)[0])
        cls_ms = (perf_counter() - t1) * 1000.0
        total_ms = (perf_counter() - t0) * 1000.0

        return {
            "box": [round(left, 5), round(top, 5), round(right, 5), round(bottom, 5)],
            "gesture": gesture,
            "timing_ms": {
                "detection": round(det_ms, 2),
                "classification": round(cls_ms, 2),
                "total": round(total_ms, 2),
            },
        }