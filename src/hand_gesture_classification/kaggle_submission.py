"""Predict, checkpoint, and validate the two course Kaggle CSV formats."""

import argparse
import csv
import fcntl
import hashlib
import json
from functools import cache
from math import isfinite
from pathlib import Path

import joblib
import numpy as np
from joblib import Parallel, delayed, parallel_config
from PIL import Image, ImageOps
from threadpoolctl import threadpool_limits

from .classification import pixel_hog64_spacing_features


EDGES = ("left", "top", "right", "bottom")
ARTIFACTS = {
    "a": (
        "track_a_full/model.joblib",
        "track_a_fine_combined/tuning_metrics.json",
        "track_a_fine_combined/fine_detector.ubj",
        "track_a_fine_combined/final_models/ranker.joblib",
        "track_a_fine_combined/final_models/final_crop.joblib",
        "track_a_full_combined/final_models/foreground.joblib",
        "track_a_meta_ranker_25k/run.json",
        "track_a_meta_ranker_25k/tuning_metrics.json",
        "track_a_meta_ranker_25k/meta_ranker.joblib",
        "track_a_fourth_pass/tuning_metrics.json",
        "track_a_boosted_rerank_full_30000/vote_fusion/metrics.json",
        "track_a_boosted_rerank_full/boosted_detector.ubj",
        "track_a_hand_appearance_25k/verifier.joblib",
        *(f"{folder}/{edge}.joblib" for folder in (
            "track_a_edge_refinement", "track_a_edge_refinement_third", "track_a_fourth_pass/edge_models",
        ) for edge in EDGES),
    ),
    "b": ("track_b_course_crops/model.joblib",),
}
FIELDS = {"a": ("id", "x", "y", "w", "h"), "b": ("id", "label")}
BATCH_SIZE = 32


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def test_entries(data_dir, track):
    with (data_dir / "sample_submission.csv").open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != FIELDS[track]:
            raise ValueError(f"Sample submission has an unexpected Track {track.upper()} header.")
        ids = [row["id"] for row in reader]
    if not ids or "" in ids or len(ids) != len(set(ids)):
        raise ValueError("Sample submission must contain unique, nonempty IDs.")
    images = {}
    for path in (data_dir / "test").iterdir():
        if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png"}:
            if path.stem in images:
                raise ValueError(f"Duplicate test image ID: {path.stem}")
            images[path.stem] = path
    if set(ids) != images.keys():
        raise ValueError("The sample submission IDs and test filenames do not match.")
    return [(image_id, images[image_id]) for image_id in ids]


@cache
def detector(artifacts):
    from .pipeline import TrackADetector

    return TrackADetector(artifacts)


@cache
def classifier(artifacts):
    return joblib.load(artifacts / ARTIFACTS["b"][0], mmap_mode="r")


def detect_rows(artifacts, entries):
    model = detector(artifacts)
    rows = []
    for image_id, path in entries:
        with Image.open(path) as photo:
            box = model.detect(ImageOps.exif_transpose(photo).convert("RGB"))
        if box is None:
            raise ValueError(f"Track A produced no candidate for test image {image_id}.")
        left, top, right, bottom = map(float, box)
        rows.append((image_id, left, top, right - left, bottom - top))
    return rows


def classify_rows(artifacts, entries):
    model = classifier(artifacts)
    features = []
    for _, path in entries:
        with Image.open(path) as crop:
            features.append(pixel_hog64_spacing_features(crop, spatial=True))
    return [(image_id, str(label)) for (image_id, _), label in zip(
        entries, model.predict(np.stack(features)), strict=True,
    )]


def read_csv(path, track):
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.reader(stream)
        if tuple(next(reader, ())) != FIELDS[track]:
            raise ValueError(f"Unexpected header in {path}.")
        return list(reader)


def write_csv(path, track, rows):
    temporary = path.with_suffix(".csv.tmp")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(FIELDS[track])
        writer.writerows(rows)
    temporary.replace(path)


def validate(rows, entries, track, labels=()):
    if [row[0] for row in rows if row] != [image_id for image_id, _ in entries]:
        raise ValueError("Prediction IDs differ from the template or are out of order.")
    for row in rows:
        if len(row) != len(FIELDS[track]):
            raise ValueError(f"Unexpected prediction width for {row[0]}.")
        if track == "a":
            x, y, w, h = map(float, row[1:])
            if not (all(map(isfinite, (x, y, w, h))) and 0 <= x < 1 and 0 <= y < 1
                    and w > 0 and h > 0 and x + w <= 1 + 1e-12 and y + h <= 1 + 1e-12):
                raise ValueError(f"Invalid normalized hand box for {row[0]}.")
        elif row[1] not in labels:
            raise ValueError(f"Invalid Track B label for {row[0]}.")


def predict_batch(track, artifacts, path, entries):
    predict = detect_rows if track == "a" else classify_rows
    write_csv(path, track, predict(artifacts, entries))


def run(track, data_dir, artifacts, output, limit, workers):
    entries = test_entries(data_dir, track)
    if limit is not None:
        entries = entries[:limit]
    output.parent.mkdir(parents=True, exist_ok=True)
    cache_path = output.with_name(f".{output.name}.track-{track}-batches")
    cache_path.mkdir(exist_ok=True)
    config_path = cache_path / "run.json"
    config = {
        "track": track, "batch_size": BATCH_SIZE,
        "images": [[image_id, str(path.resolve()), path.stat().st_size, path.stat().st_mtime_ns]
                   for image_id, path in entries],
        "models": {name: digest(artifacts / name) for name in ARTIFACTS[track]},
    }
    with (cache_path / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if config_path.exists() and json.loads(config_path.read_text()) != config:
            raise ValueError("The output's checkpoints belong to a different data set or model. Choose a new output path.")
        config_path.write_text(json.dumps(config) + "\n")
        chunks = [entries[i:i + BATCH_SIZE] for i in range(0, len(entries), BATCH_SIZE)]
        paths = [cache_path / f"{index:04d}.csv" for index in range(len(chunks))]
        missing = [(path, batch) for path, batch in zip(paths, chunks, strict=True) if not path.is_file()]
        done = len(paths) - len(missing)
        print(f"Track {track.upper()}: {len(entries):,} test images, {done}/{len(paths)} batches saved.", flush=True)
        # Track A repeatedly scans full photos. Track B's libsvm scoring can
        # share the fitted model between threads.
        if missing:
            backend = {"backend": "loky", "inner_max_num_threads": 1} if track == "a" else {"backend": "threading"}
            with threadpool_limits(limits=1), parallel_config(**backend):
                with Parallel(n_jobs=workers, return_as="generator_unordered", batch_size=1) as pool:
                    completed = pool(delayed(predict_batch)(track, artifacts, path, batch) for path, batch in missing)
                    for index, _ in enumerate(completed, start=done + 1):
                        if index % 10 == 0 or index == len(paths):
                            print(f"Track {track.upper()}: {index}/{len(paths)} batches saved.", flush=True)
        rows = [row for path in paths for row in read_csv(path, track)]
        labels = set(classifier(artifacts).classes_) if track == "b" else ()
        validate(rows, entries, track, labels)
        write_csv(output, track, rows)
    print(f"Validated {len(rows):,} rows in {output}.", flush=True)


def main(root):
    config = root / "submission.json"
    bundled_track = json.loads(config.read_text())["track"] if config.exists() else None
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--track", choices=FIELDS, default=bundled_track, required=bundled_track is None)
    parser.add_argument("--data-dir", type=Path, required=True, help="Directory containing test/ and sample_submission.csv.")
    parser.add_argument("--artifacts", type=Path, default=root / "artifacts")
    parser.add_argument("--output", type=Path, default=Path("submissions.csv"))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int, help="Predict on the first N template IDs for a smoke test.")
    args = parser.parse_args()
    if args.workers < 1 or (args.limit is not None and args.limit < 1):
        parser.error("Worker count and test limit must be positive.")
    if bundled_track is not None and args.track != bundled_track:
        parser.error(f"This ZIP contains Track {bundled_track.upper()} checkpoints.")
    run(args.track, args.data_dir, args.artifacts, args.output, args.limit, args.workers)
