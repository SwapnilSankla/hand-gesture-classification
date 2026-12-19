"""Select contour settings on training people and evaluate on local test photos."""

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path
from random import Random

import joblib
import numpy as np
from PIL import Image

from .color_contours import ContourSettings
from .data import HandAnnotation, normalized_box_to_pixels, read_annotations, split_by_person
from .train_track_a import image_path
from .train_track_a_contours import fit_contour_ranker, prediction_metrics, score_photo, write_predictions


def photo_conditions(photos: Path, row: HandAnnotation) -> dict[str, str]:
    """Label photo conditions with simple, reproducible image measurements."""
    with Image.open(image_path(photos, row)) as image:
        grayscale = image.convert("L")
    grayscale.thumbnail((160, 160), Image.Resampling.BILINEAR)
    left, top, right, bottom = normalized_box_to_pixels(row.box, grayscale.size)
    values = np.asarray(grayscale)
    hand_mean = values[top:bottom, left:right].mean()
    surrounding = np.ones(values.shape, dtype=bool)
    surrounding[top:bottom, left:right] = False
    background_std = values[surrounding].std() if surrounding.any() else 0.0
    hand_area = row.box[2] * row.box[3]
    return {
        "hand_area": "small" if hand_area < 0.02 else "medium" if hand_area < 0.06 else "large",
        "hand_luminance": "dark" if hand_mean < 80 else "medium" if hand_mean < 160 else "bright",
        "background_variation": "low" if background_std < 35 else "medium" if background_std < 60 else "high",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("dataset/track_a_data"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/track_a_contour_stages"))
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("The number of workers must be positive.")

    seed = 42
    photos = args.data_dir / "photos/train"
    rows = list(read_annotations(args.data_dir / "train.csv"))
    train, test = split_by_person(rows, test_size=0.2, seed=seed)
    training_sample = Random(seed).sample(train, 10_000)
    test_sample = Random(seed).sample(test, 400)
    inner_train, inner_test = split_by_person(training_sample, test_size=0.2, seed=43)
    fit_rows = Random(seed).sample(inner_train, 3_000)
    validation_rows = Random(seed).sample(inner_test, 600)
    fit_people = {row.user_id for row in fit_rows}
    validation_people = {row.user_id for row in validation_rows}
    test_people = {row.user_id for row in test_sample}
    if fit_people & validation_people or {row.user_id for row in training_sample} & test_people:
        raise ValueError("The inner or outer split contains shared people.")

    evaluated = {}

    def evaluate(settings: ContourSettings) -> dict:
        if settings not in evaluated:
            model, count = fit_contour_ranker(photos, fit_rows, settings, args.workers, seed)
            predictions = [score_photo(photos, row, model, settings) for row in validation_rows]
            evaluated[settings] = {"settings": asdict(settings), "training_contours": count, **prediction_metrics(predictions)}
        return evaluated[settings]

    def compare_stage(stage: str, reference: ContourSettings, changes: dict[str, dict]) -> tuple[ContourSettings, dict]:
        print(f"Comparing {stage} on the inner validation split.", flush=True)
        choices = {"stage reference": reference, **{name: replace(reference, **change) for name, change in changes.items()}}
        trials = []
        for name, settings in choices.items():
            metrics = evaluate(settings)
            trials.append({"name": name, **metrics})
            print(f"  {name}: mean IoU {metrics['mean_iou']:.4f}, candidate coverage {metrics['best_available_fraction_iou_at_least_0_5']:.2%}", flush=True)
        winner = max(trials, key=lambda row: row["mean_iou"])
        return choices[winner["name"]], {"stage": stage, "selected": winner["name"], "trials": trials}

    selected, colors = compare_stage("colour thresholds", ContourSettings(), {
        "RGB": {"color_rule": "rgb"},
        "HSV": {"color_rule": "hsv"},
        "wider YCbCr": {"color_rule": "ycbcr-wide"},
        "tighter YCbCr": {"color_rule": "ycbcr-tight"},
    })
    selected, morphology = compare_stage("morphology", selected, {
        "raw mask": {"opening_radius": 0, "closing_radius": 0},
        "opening only": {"closing_radius": 0},
        "stronger closing": {"closing_radius": 5},
    })
    selected, contours = compare_stage("contours and boxes", selected, {
        "allow smaller components": {"min_area_fraction": 0.00025},
        "10% box padding": {"padding_fraction": 0.10},
        "omit contour compactness": {"use_contour_shape": False},
    })
    print(f"Refitting the selected settings on {len(training_sample):,} training photos.", flush=True)
    model, count = fit_contour_ranker(photos, training_sample, selected, args.workers, seed)
    predictions = [score_photo(photos, row, model, selected) for row in test_sample]

    condition_groups = {}
    for row, prediction in zip(test_sample, predictions, strict=True):
        for dimension, condition in photo_conditions(photos, row).items():
            condition_groups.setdefault(dimension, {}).setdefault(condition, []).append(prediction)
    slices = {
        dimension: {
            condition: {"photos": len(results), **prediction_metrics(results)}
            for condition, results in groups.items()
        }
        for dimension, groups in condition_groups.items()
    }
    local = {"photos": len(predictions), "training_contours": count, **prediction_metrics(predictions)}
    report = {
        "seed": seed,
        "inner_seed": 43,
        "inner_train_photos": len(fit_rows),
        "inner_validation_photos": len(validation_rows),
        "stages": [colors, morphology, contours],
        "selected_settings": asdict(selected),
        "local_test": local,
        "local_test_slices": slices,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, args.output_dir / "model.joblib")
    (args.output_dir / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    write_predictions(args.output_dir / "local_predictions.csv", predictions)
    print(f"Local test mean IoU {local['mean_iou']:.4f}, share at IoU ≥ 0.5 {local['fraction_iou_at_least_0_5']:.2%}.")


if __name__ == "__main__":
    main()
