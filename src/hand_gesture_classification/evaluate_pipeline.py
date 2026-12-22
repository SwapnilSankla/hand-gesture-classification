"""Evaluate Track B on saved Track A boxes and annotated boxes for the same photos."""

import argparse
import csv
import json
from pathlib import Path

import joblib
import numpy as np
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score

from .data import normalized_box_to_pixels, read_annotations
from .pipeline import TRACK_B_MODEL, classify_crops, crop_hand
from .train_track_a_full import save_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    parser.add_argument("--data-dir", type=Path, default=Path("dataset/track_a_data"))
    args = parser.parse_args()
    with (args.artifacts / "track_a_fourth_pass/predictions.csv").open(newline="", encoding="utf-8") as stream:
        saved = list(csv.DictReader(stream))
    if len(saved) != 2000 or len({row["image_id"] for row in saved}) != 2000:
        raise ValueError("Expected the 2,000 distinct photos from the fourth-pass run.")
    ids = {row["image_id"] for row in saved}
    truth = {row.image_id: row for row in read_annotations(args.data_dir / "train.csv") if row.image_id in ids}
    model = joblib.load(args.artifacts / TRACK_B_MODEL)

    predictions = []
    for start in range(0, len(saved), 64):
        original, detected = [], []
        for row in saved[start:start + 64]:
            annotation = truth[row["image_id"]]
            if annotation.user_id != row["user_id"]:
                raise ValueError("The Track A prediction and annotation lists differ.")
            box = tuple(float(row[key]) for key in ("left", "top", "right", "bottom"))
            with Image.open(args.data_dir / "photos/train" / f"{annotation.image_id}.jpg") as photo:
                original.append(photo.crop(normalized_box_to_pixels(annotation.box, photo.size)).convert("RGB"))
                detected.append(crop_hand(photo, box) if box[2] > box[0] and box[3] > box[1] else None)
        available = np.array([crop is not None for crop in detected])
        predicted = np.full(len(detected), "", dtype=object)
        if available.any():
            predicted[available] = classify_crops(model, [crop for crop in detected if crop is not None])
        predictions.extend(zip(classify_crops(model, original), predicted, strict=True))

    expected = np.array([truth[row["image_id"]].sign for row in saved])
    detected_iou = np.array([float(row["refined_iou"]) for row in saved])
    annotated, pipeline = np.asarray(predictions, dtype=str).T
    report = {"photos": len(saved)}
    for label, guesses in (("annotated_crops", annotated), ("detected_crops", pipeline)):
        report[label] = {"accuracy": accuracy_score(expected, guesses),
                         "macro_f1": f1_score(expected, guesses, labels=model.classes_, average="macro", zero_division=0)}
    report["detected_crops_by_iou"] = [
        {"minimum_iou": lo, "photos": int(mask.sum()),
         "accuracy": float((expected[mask] == pipeline[mask]).mean()) if mask.any() else None}
        for lo, hi in ((0, 0.5), (0.5, 0.75), (0.75, np.inf))
        for mask in [(detected_iou >= lo) & (detected_iou < hi)]
    ]
    output = args.artifacts / "gesture_pipeline"
    output.mkdir(exist_ok=True)
    save_json(output / "metrics.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
