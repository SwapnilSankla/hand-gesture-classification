"""Fit a camera hand rejection rule using true-hand and background crops."""

import argparse
import json
from functools import partial
from pathlib import Path
from typing import NamedTuple

import numpy as np
from joblib import Parallel, delayed, parallel_config
from PIL import Image, ImageOps
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .compare_track_a_edge_refinement import truth_corners
from .compare_track_a_full_combined import training_plan
from .data import normalized_box_to_pixels
from .pipeline import GesturePipeline
from .refine_track_a_boxes import ious_for_boxes
from .rerank_track_a_rectangles import load_predictions
from .train_track_a import image_path
from .train_track_a_full import SEED, save_json


class Observation(NamedTuple):
    evidence: np.ndarray
    background: bool
    iou: float
    user: str


def background_view(photo, annotation):
    x, y, w, h = annotation
    # Removing a generous margin keeps clipped fingers out of the background view.
    candidates = ((0, 0, x - .1 * w, 1), (x + 1.1 * w, 0, 1 - x - 1.1 * w, 1),
                  (0, 0, 1, y - .1 * h), (0, y + 1.1 * h, 1, 1 - y - 1.1 * h))
    box = max(candidates, key=lambda item: item[2] * item[3])
    if min(box[2:]) < .18:
        return None
    return photo.crop(normalized_box_to_pixels(box, photo.size))


def collect(artifacts, photos, rows):
    observations = []
    with threadpool_limits(limits=2):
        model = GesturePipeline(artifacts)
        for row in rows:
            with Image.open(image_path(photos, row)) as image:
                photo = ImageOps.exif_transpose(image).convert("RGB")
            background = background_view(photo, row.box)
            for frame, is_background in ((photo, False), (background, True)):
                if frame is None:
                    continue
                frame.thumbnail((640, 640), Image.Resampling.LANCZOS)
                candidate = model.camera_candidate(frame)
                if candidate is None:
                    observations.append(Observation(np.full(9, np.nan), is_background, 0.0, row.user_id))
                    continue
                box, evidence = candidate
                iou = 0.0 if is_background else ious_for_boxes(box[None], truth_corners(np.asarray(row.box)))[0]
                observations.append(Observation(evidence, is_background, iou, row.user_id))
    return observations


def collect_parallel(artifacts, photos, rows, workers):
    chunks = [rows[i::workers] for i in range(workers)]
    work = partial(collect, artifacts, photos)
    with parallel_config(backend="loky", inner_max_num_threads=2):
        batches = Parallel(n_jobs=workers)(delayed(work)(chunk) for chunk in chunks)
    return [row for batch in batches for row in batch]


def arrays(rows):
    x = np.stack([row.evidence for row in rows])
    return x, np.asarray([row.background for row in rows]), np.asarray([row.iou for row in rows])


def report(rows, scores, threshold):
    _, background, iou = arrays(rows)
    accepted = scores >= threshold
    valid = ~background & (iou >= .5)
    bad = ~background & (iou < .25)
    return {
        "background_views": int(background.sum()), "background_rejected": int((background & ~accepted).sum()),
        "usable_hand_boxes": int(valid.sum()), "usable_hand_boxes_retained": int((valid & accepted).sum()),
        "poor_boxes": int(bad.sum()), "poor_boxes_rejected": int((bad & ~accepted).sum()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    parser.add_argument("--data-dir", type=Path, default=Path("dataset/track_a_data"))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--retain", type=float, default=.97,
                        help="Minimum fraction of usable hand boxes to keep on the threshold split.")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if not 0 < args.retain <= 1:
        parser.error("--retain must be greater than 0 and at most 1")
    _, _, _, _, _, tune, test, _ = training_plan(args.data_dir, args.artifacts)
    test_ids = {row["image_id"] for row in load_predictions(args.artifacts / "track_a_fourth_pass/predictions.csv")}
    eligible_test = [row for row in test if row.image_id in test_ids]
    rng = np.random.default_rng(SEED)
    tuning = [tune[i] for i in rng.choice(len(tune), 240, replace=False)]
    held_out = [eligible_test[i] for i in rng.choice(len(eligible_test), 120, replace=False)]
    if {row.user_id for row in tuning} & {row.user_id for row in held_out}:
        raise ValueError("Gate calibration and test must use different people.")
    photos = args.data_dir / "photos/train"
    print("Collecting 240 calibration pairs.", flush=True)
    rows = collect_parallel(args.artifacts, photos, tuning, args.workers)
    x, background, iou = arrays(rows)
    groups = [row.user for row in rows]
    train, tune_index = next(GroupShuffleSplit(n_splits=1, test_size=.35, random_state=SEED).split(x, groups=groups))
    valid = np.isfinite(x).all(axis=1)
    usable = ~background & (iou >= .5)
    clear = valid & (usable | background | (iou < .25))
    fit = train[clear[train]]
    model = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", random_state=SEED))
    model.fit(x[fit], usable[fit])

    def confidence(evidence):
        scores = np.full(len(evidence), -np.inf)
        valid_evidence = np.isfinite(evidence).all(axis=1)
        scores[valid_evidence] = model.predict_proba(evidence[valid_evidence])[:, 1]
        return scores

    tune_scores = confidence(x[tune_index])
    positives = np.sort(tune_scores[usable[tune_index]])
    if not len(positives):
        raise ValueError("The threshold split contains no usable hand boxes.")
    # Take the highest threshold that satisfies the hand-retention target.
    thresholds = {
        retention: float(positives[len(positives) - int(np.ceil(retention * len(positives)))])
        for retention in (.90, args.retain)
    }
    threshold = thresholds[args.retain]
    validation = report([rows[i] for i in tune_index], tune_scores, threshold)
    scale, lr = model[0], model[1]
    coefficients = lr.coef_[0] / scale.scale_
    gate = {"coefficients": coefficients.tolist(), "intercept": float(lr.intercept_[0] - coefficients @ scale.mean_),
            "threshold": threshold}
    print("Locked calibration:", json.dumps(validation), flush=True)

    print("Checking 120 held-out pairs.", flush=True)
    test_rows = collect_parallel(args.artifacts, photos, held_out, args.workers)
    test_scores = confidence(arrays(test_rows)[0])
    metrics = {
        "tuning_target": args.retain, "tuning": validation,
        "test": report(test_rows, test_scores, threshold),
        "original_threshold": thresholds[.90],
        "original_test": report(test_rows, test_scores, thresholds[.90]),
    }
    output = args.artifacts / "camera_hand_gate"
    output.mkdir(exist_ok=True)
    save_json(output / "gate.json", gate)
    save_json(output / "metrics.json", metrics)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
