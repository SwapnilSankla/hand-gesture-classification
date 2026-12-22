"""Fit a Track B classifier on the crop recipe provided with the competition."""

import argparse
import csv
import fcntl
import json
import runpy
from functools import partial
from pathlib import Path

import joblib
import numpy as np
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score

from .classification import pixel_hog64_spacing_features
from .compare_track_a_edge_refinement import digest
from .compare_track_a_rerankers import mean_gain_interval
from .compare_track_b_detector_crops import compare, fit, read_scores
from .data import read_annotations, split_by_person
from .rerank_track_a_rectangles import load_predictions
from .train_track_a import image_path
from .train_track_a_full import SEED, feature_shards, save_json


def crop_batch(photos, recipe_path, _, rows):
    make_crop = runpy.run_path(str(recipe_path))["make_crop"]
    features = []
    for row in rows:
        with Image.open(image_path(photos, row)) as photo:
            crop = make_crop(photo, row.box)
            features.append(pixel_hog64_spacing_features(crop, spatial=True))
    return {"features": np.stack(features)}


def summarize_subset(root, path, test, classes):
    reference = load_predictions(path)
    by_id = {row["image_id"]: row for row in read_scores(root / "course_test_predictions.csv", test)}
    if len(reference) != 2000 or len({row["image_id"] for row in reference}) != 2000:
        raise ValueError("Expected the same 2,000 held-out photos used in the course crop pilot.")
    subset = [by_id[row["image_id"]] for row in reference]
    if any(row["user_id"] != old["user_id"] for row, old in zip(subset, reference, strict=True)):
        raise ValueError("The saved photo users differ across evaluations.")
    truth = np.asarray([row["truth"] for row in subset])
    old, new = (np.asarray([row[field] for row in subset]) for field in ("baseline", "mixed"))
    delta = (new == truth).astype(int) - (old == truth)
    return {
        "photos": len(subset),
        **{name: {"accuracy": accuracy_score(truth, guess),
                   "macro_f1": f1_score(truth, guess, labels=classes, average="macro")}
           for name, guess in (("baseline", old), ("course_trained", new))},
        "accuracy_gain_ci_95_by_user": mean_gain_interval(delta, [row["user_id"] for row in subset], SEED),
    }


def run(args, root):
    reference_path = args.artifacts / "track_b_detector_crops_spatial_spacing/model.joblib"
    annotations = args.data_dir / "train.csv"
    recipe = args.data_dir / "crop_recipe.py"
    test_subset = args.artifacts / "track_a_fourth_pass/predictions.csv"
    train, test = split_by_person(list(read_annotations(annotations)), test_size=.2, seed=SEED)
    if {row.user_id for row in train} & {row.user_id for row in test}:
        raise ValueError("The training and test splits include the same people.")
    metrics_path = reference_path.with_name("metrics.json")
    reference_counts = json.loads(metrics_path.read_text())
    if (len(train), len(test)) != (reference_counts["annotated_training_crops"], reference_counts["annotated_test"]["photos"]):
        raise ValueError("The course data does not match the original Track B split sizes.")
    # Match identities and order with the previous test report before loading features.
    read_scores(reference_path.with_name("annotated_test_predictions.csv"), test)
    sources = (annotations, recipe, reference_path, test_subset)
    config = {"schema": 1, "source_sha256": {str(p): digest(p) for p in sources}}
    manifest = root / "run.json"
    if manifest.is_file() and json.loads(manifest.read_text()) != config:
        raise ValueError("Existing course crop checkpoints use different inputs.")
    save_json(manifest, config)

    photos = args.data_dir / "photos/train"
    build = partial(crop_batch, photos, recipe)
    train_files = feature_shards(root, "course_train", train, args.workers, build)
    model, training = fit(root, train, train_files, [])
    reference = joblib.load(reference_path, mmap_mode="r")
    test_files = feature_shards(root, "course_test", test, args.workers, build)
    full = compare(root, "course_test", test, test_files, (reference, model), args.workers)
    name = root / "course_test_predictions.csv"
    paired = read_scores(name, test)
    delta = np.asarray([int(r["mixed"] == r["truth"]) - int(r["baseline"] == r["truth"]) for r in paired])
    full["course_trained"] = full.pop("mixed")
    full["accuracy_gain_ci_95_by_user"] = mean_gain_interval(delta, [row.user_id for row in test], SEED)
    subset = summarize_subset(root, test_subset, test, reference.classes_)
    report = training | {"course_test": full, "course_test_subset": subset}
    save_json(root / "metrics.json", report)
    print(json.dumps(report, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("dataset/track_b_data"))
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    root = args.artifacts / "track_b_course_crops"
    root.mkdir(parents=True, exist_ok=True)
    with (root / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args, root)


if __name__ == "__main__":
    main()
