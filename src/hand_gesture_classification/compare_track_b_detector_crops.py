"""Retrain Track B using annotated crops and person-held-out Track A boxes."""

import argparse
import csv
import fcntl
import hashlib
import json
from functools import partial
from pathlib import Path
from random import Random
from time import perf_counter

import joblib
import numpy as np
from joblib import Parallel, delayed
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .classification import pixel_hog64_features, pixel_hog64_spacing_features
from .compare_track_a_edge_refinement import digest, truth_corners
from .compare_track_a_fourth_pass import TRAIN_PHOTOS
from .compare_track_a_full_combined import training_plan
from .compare_track_a_refined_crops import read_arrays
from .data import read_annotations, split_by_person
from .pipeline import TRACK_B_MODEL, crop_hand
from .refine_track_a_boxes import ious_for_boxes
from .rerank_track_a_rectangles import load_predictions
from .track_a_full_combined_finish import COORDINATES
from .train_track_a import image_path
from .train_track_a_full import SEED, feature_shards, save_json, save_model
from .train_track_b import extract_features


MIN_IOU = 0.5
MAX_DUPLICATE_IOU = 0.85
FEATURE_COUNT = 2548


def select_boxes(boxes, scores):
    eligible = np.flatnonzero(scores >= MIN_IOU)
    if not len(eligible):
        return eligible
    best, *rest = eligible
    if rest:
        different = ious_for_boxes(boxes[rest], boxes[best]) <= MAX_DUPLICATE_IOU
        if different.any():
            return np.asarray([best, np.asarray(rest)[different][0]])
    return np.asarray([best])


def detector_training_rows(args, track_b_train):
    art = args.artifacts
    _, _, _, clean, _, _, _, _ = training_plan(args.data_dir, art)
    meta = json.loads((art / "track_a_meta_ranker_25k/run.json").read_text())
    fourth = json.loads((art / "track_a_fourth_pass/run.json").read_text())
    seen = Random(SEED).sample(clean, meta["verifier_photos"])
    seen_ids = {row.image_id for row in seen}
    meta_rows = Random(SEED + 1).sample([row for row in clean if row.image_id not in seen_ids], meta["training_photos"])
    seen_users = {row.user_id for row in seen + meta_rows}
    rows = Random(SEED + 2).sample([row for row in clean if row.user_id not in seen_users], TRAIN_PHOTOS)
    actual_hash = hashlib.sha256("\n".join(row.image_id for row in rows).encode()).hexdigest()
    if actual_hash != fourth["training_ids"]:
        raise ValueError("The detector crop order differs from the fourth-pass training split.")
    if not {row.image_id for row in rows} <= {row.image_id for row in track_b_train}:
        raise ValueError("The detector crops include photos outside the Track B training split.")
    cached = sorted((art / "track_a_fourth_pass_rerank/training").glob("*.npz"))
    if not cached:
        raise FileNotFoundError("Run Experiment 10 to generate person-held-out detector crops.")
    boxes, iou = (read_arrays(cached, key) for key in ("boxes", "iou"))
    if len(boxes) != len(rows) or len(iou) != len(rows):
        raise ValueError("Expected one cached candidate group per detector training photo.")
    for row, candidates, scores in zip(rows, boxes, iou, strict=True):
        valid = scores >= 0
        np.testing.assert_allclose(
            ious_for_boxes(candidates[valid], truth_corners(np.asarray(row.box))), scores[valid], rtol=0, atol=1e-12,
        )
    selected = [group[select_boxes(group, scores)] for group, scores in zip(boxes, iou, strict=True)]
    return rows, cached, selected


def annotated_batch(photos, extract, _, rows):
    return {"features": extract_features(photos, rows, extract)}


def detected_training_batch(photos, boxes, extract, width, start, rows):
    features, labels, weights = [], [], []
    for row, group in zip(rows, boxes[start:start + len(rows)], strict=True):
        if not len(group):
            continue
        with Image.open(image_path(photos, row)) as photo:
            features.extend(extract(crop_hand(photo, box)) for box in group)
        labels.extend([row.sign] * len(group))
        weights.extend([1 / len(group)] * len(group))
    return {"features": np.asarray(features, dtype=np.float32).reshape(-1, width),
            "labels": np.asarray(labels, dtype=str), "weights": np.asarray(weights)}


def detected_test_batch(photos, boxes, extract, width, start, rows):
    features = np.zeros((len(rows), width), dtype=np.float32)
    valid = np.zeros(len(rows), dtype=bool)
    for i, (row, box) in enumerate(zip(rows, boxes[start:start + len(rows)], strict=True)):
        if box[2] <= box[0] or box[3] <= box[1]:
            continue
        with Image.open(image_path(photos, row)) as photo:
            features[i] = extract(crop_hand(photo, box))
        valid[i] = True
    return {"features": features, "valid": valid}


def fit(root, train, annotated, detected):
    path = root / "model.joblib"
    if path.is_file() and (root / "fit.json").is_file():
        return joblib.load(path, mmap_mode="r"), json.loads((root / "fit.json").read_text())
    detector_labels = read_arrays(detected, "labels") if detected else np.empty(0, dtype=str)
    if detected and not len(detector_labels):
        raise ValueError("No detector-generated crops passed the training IoU threshold.")
    with np.load(annotated[0]) as batch:
        width = batch["features"].shape[1]
    data = np.empty((len(train) + len(detector_labels), width), dtype=np.float32)
    offset = 0
    for file in annotated + detected:
        with np.load(file) as batch:
            features = batch["features"]
        data[offset:offset + len(features)] = features
        offset += len(features)
    if offset != len(data):
        raise ValueError("The cached crop counts do not match the training labels.")
    labels = np.r_[np.asarray([row.sign for row in train]), detector_labels]
    detector_weights = read_arrays(detected, "weights") if detected else np.empty(0)
    weights = np.r_[np.ones(len(train)), detector_weights]
    print(f"Fitting SVC(C=4) on {len(train):,} annotated crops and {len(detector_labels):,} detector crops.", flush=True)
    started = perf_counter()
    model = make_pipeline(StandardScaler(), SVC(kernel="rbf", C=4, gamma="scale", cache_size=1536, verbose=True))
    model.fit(data, labels, standardscaler__sample_weight=weights, svc__sample_weight=weights)
    report = {"annotated_training_crops": len(train), "detector_training_crops": len(detector_labels),
              "fit_seconds": perf_counter() - started, "support_vectors": int(model[-1].n_support_.sum())}
    save_model(path, model)
    save_json(root / "fit.json", report)
    return model, report


def predict_cached(model, files, workers, *, detected=False):
    def predict_batch(path):
        with np.load(path) as shard:
            features = shard["features"]
            valid = shard["valid"] if detected else np.ones(len(features), dtype=bool)
        predictions = np.full(len(features), "", dtype=model.classes_.dtype)
        if valid.any():
            predictions[valid] = model.predict(features[valid])
        return predictions

    return np.concatenate(Parallel(n_jobs=workers, prefer="threads")(delayed(predict_batch)(file) for file in files))


def read_scores(path, rows):
    with path.open(newline="", encoding="utf-8") as stream:
        saved = list(csv.DictReader(stream))
    if [(row["image_id"], row["user_id"], row["truth"]) for row in saved] != [
        (row.image_id, row.user_id, row.sign) for row in rows
    ]:
        raise ValueError("Cached predictions use a different test split.")
    return saved


def compare(root, name, rows, files, models, workers, *, detected=False, reference_scores=None):
    labels = np.asarray([row.sign for row in rows])
    paths = root / f"{name}_predictions.csv"
    if paths.is_file():
        saved = read_scores(paths, rows)
        baseline, mixed = (np.asarray([row[key] for row in saved]) for key in ("baseline", "mixed"))
    else:
        print(f"Scoring {len(rows):,} {name} crops.", flush=True)
        if reference_scores is None:
            baseline = predict_cached(models[0], files, workers, detected=detected)
        else:
            baseline = np.asarray([row["mixed"] for row in read_scores(reference_scores, rows)])
        mixed = predict_cached(models[1], files, workers, detected=detected)
        temporary = paths.with_suffix(".csv.tmp")
        with temporary.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(("image_id", "user_id", "truth", "baseline", "mixed"))
            writer.writerows(
                (row.image_id, row.user_id, row.sign, old, new)
                for row, old, new in zip(rows, baseline, mixed, strict=True)
            )
        temporary.replace(paths)
    classes = models[0].classes_
    return {
        "photos": len(rows),
        **{label: {"accuracy": accuracy_score(labels, predicted),
                   "macro_f1": f1_score(labels, predicted, labels=classes, average="macro", zero_division=0)}
           for label, predicted in (("baseline", baseline), ("mixed", mixed))},
        "newly_correct": int(((baseline != labels) & (mixed == labels)).sum()),
        "newly_wrong": int(((baseline == labels) & (mixed != labels)).sum()),
    }


def run(args):
    art, root = args.artifacts, args.output_dir
    annotations = args.data_dir / "train.csv"
    train, test = split_by_person(list(read_annotations(annotations)), test_size=.2, seed=SEED)
    if {row.user_id for row in train} & {row.user_id for row in test}:
        raise ValueError("Track B training and test users overlap.")
    detector_train, source_files, selected = detector_training_rows(args, train)
    paired_reference = None
    feature_name = None
    if args.spatial_spacing:
        paired_reference = art / "track_b_detector_crops_spacing"
        feature_name = "pixels_hog64_spatial_spacing"
        extract, width = partial(pixel_hog64_spacing_features, spatial=True), FEATURE_COUNT + 144 + 432
    elif args.finger_spacing:
        paired_reference = art / "track_b_detector_crops"
        feature_name = "pixels_hog64_spacing"
        extract, width = pixel_hog64_spacing_features, FEATURE_COUNT + 144
    else:
        extract, width = pixel_hog64_features, FEATURE_COUNT
    reference_path = art / TRACK_B_MODEL
    reference_metrics = json.loads(reference_path.with_name("metrics.json").read_text())
    if (len(train), len(test)) != (reference_metrics["train_photos_used"], reference_metrics["local_test_photos"]):
        raise ValueError("The original Track B split differs from the current data.")
    test_path = art / "track_a_fourth_pass/predictions.csv"
    saved = load_predictions(test_path)
    by_id = {row.image_id: row for row in test}
    detected_test = [by_id[row["image_id"]] for row in saved]
    if len(detected_test) != 2000 or len({row.image_id for row in detected_test}) != 2000 or any(
        row.user_id != prediction["user_id"] for row, prediction in zip(detected_test, saved, strict=True)
    ):
        raise ValueError("Expected the same 2,000 detected test photos as Experiment 9.")
    boxes = np.asarray([[float(row[key]) for key in COORDINATES] for row in saved])
    manifest = root / "run.json"
    config = {"schema": 1, "minimum_training_iou": MIN_IOU, "maximum_duplicate_iou": MAX_DUPLICATE_IOU,
              "source_sha256": [digest(path) for path in (annotations, reference_path, test_path, *source_files)]}
    if paired_reference is not None:
        sources = [paired_reference / name for name in (
            "model.joblib", "metrics.json", "detected_test_predictions.csv", "annotated_test_predictions.csv",
        )]
        config |= {"features": feature_name, "mixed_reference_sha256": [digest(path) for path in sources]}
    if manifest.is_file() and json.loads(manifest.read_text()) != config:
        raise ValueError("Existing checkpoints use different inputs.")
    save_json(manifest, config)

    photos = args.data_dir / "photos/train"
    annotated = feature_shards(root, "annotated_train", train, args.workers, partial(annotated_batch, photos, extract))
    detected = feature_shards(root, "detected_train", detector_train, args.workers,
                              partial(detected_training_batch, photos, selected, extract, width))
    mixed, fit_metrics = fit(root, train, annotated, detected)
    reference = joblib.load(paired_reference / "model.joblib" if paired_reference is not None else reference_path, mmap_mode="r")
    models = reference, mixed

    test_crops = feature_shards(root, "detected_test", detected_test, args.workers,
                                partial(detected_test_batch, photos, boxes, extract, width))
    detected_report = compare(
        root, "detected_test", detected_test, test_crops, models, args.workers, detected=True,
        reference_scores=paired_reference / "detected_test_predictions.csv" if paired_reference is not None else None,
    )
    pipeline_report = art / "gesture_pipeline/metrics.json"
    if paired_reference is not None:
        prior = json.loads((paired_reference / "metrics.json").read_text())
        saved_detected = prior["detected_test"]["mixed"]
        reference_metrics = prior["annotated_test"]["mixed"]
    else:
        saved_detected = json.loads(pipeline_report.read_text())["detected_crops"] if pipeline_report.is_file() else None
    if saved_detected is not None:
        for metric in ("accuracy", "macro_f1"):
            np.testing.assert_allclose(detected_report["baseline"][metric], saved_detected[metric], rtol=0, atol=1e-12)
    print("Detected-crop comparison:", json.dumps(detected_report), flush=True)
    test_crops = feature_shards(root, "annotated_test", test, args.workers, partial(annotated_batch, photos, extract))
    annotated_report = compare(
        root, "annotated_test", test, test_crops, models, args.workers,
        reference_scores=paired_reference / "annotated_test_predictions.csv" if paired_reference is not None else None,
    )
    for metric in ("accuracy", "macro_f1"):
        np.testing.assert_allclose(annotated_report["baseline"][metric], reference_metrics[metric], rtol=0, atol=1e-12)
    report = fit_metrics | {
        "detector_training_photos": sum(bool(len(boxes)) for boxes in selected),
        "annotated_test": annotated_report, "detected_test": detected_report,
    }
    save_json(root / "metrics.json", report)
    print(json.dumps(report, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    parser.add_argument("--data-dir", type=Path, default=Path("dataset/track_a_data"))
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    variants = parser.add_mutually_exclusive_group()
    variants.add_argument("--finger-spacing", action="store_true", help="Add opposite-edge spacing to the mixed-crop model.")
    variants.add_argument("--spatial-spacing", action="store_true", help="Add position-specific spacing to the spacing model.")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.output_dir is None:
        suffix = "_spatial_spacing" if args.spatial_spacing else "_spacing" if args.finger_spacing else ""
        args.output_dir = args.artifacts / f"track_b_detector_crops{suffix}"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args)


if __name__ == "__main__":
    main()
