"""Refine the fourth-pass winner with hand boundary profiles."""

import argparse
import fcntl
import hashlib
import json
from functools import partial
from pathlib import Path
from random import Random

import joblib
import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates
from threadpoolctl import threadpool_limits

from .color_contours import segmented_mask
from .compare_track_a_edge_refinement import MAX_EDGE_SHIFT, digest, edge_scales, fit_edge_models, truth_corners
from .compare_track_a_fourth_pass import TRAIN_PHOTOS, evaluate_batch, write_test
from .compare_track_a_full_combined import training_plan
from .compare_track_a_last_refiner import STRENGTHS
from .compare_track_a_refined_crops import read_arrays
from .refine_track_a_boxes import TRAIN_MIN_IOU, ious_for_boxes
from .rerank_track_a_rectangles import load_predictions
from .track_a_full_combined_finish import COORDINATES
from .train_track_a import image_path
from .train_track_a_full import SEED, feature_shards, save_json


OFFSETS = np.linspace(-0.25, 0.25, 13)
TANGENTS = (np.arange(32) + 0.5) / 32
PROFILE_WIDTH = 4 + 4 * len(OFFSETS) * 5 * 4


def sample_grid(values, y, x):
    height, width = values.shape
    coords = np.asarray([y * height - .5, x * width - .5])
    return map_coordinates(values, coords, order=1, mode="nearest", prefilter=False)


def edge_features(photo, box, colour):
    return edge_profiles(photo, box[None], colour)[0]


def edge_profiles(photo, boxes, colour):
    chroma = np.asarray(photo.convert("YCbCr"), dtype=np.float32) / 255
    mask = segmented_mask(photo, colour).astype(np.float32)
    return np.stack([profile_for_box(chroma, mask, box) for box in boxes])


def profile_for_box(chroma, mask, box):
    left, top, right, bottom = box
    width, height = right - left, bottom - top
    # Sample from outside to inside on each side. Retain one aggregate over
    # the whole side and four local profiles along the side.
    profiles = [box]
    for base, scale, direction, tangent, vertical_side in (
        (left, width, 1, top + TANGENTS * height, True),
        (top, height, 1, left + TANGENTS * width, False),
        (right, width, -1, top + TANGENTS * height, True),
        (bottom, height, -1, left + TANGENTS * width, False),
    ):
        inner = base + direction * scale * (OFFSETS[:, None] + 1 / 64)
        outer = base + direction * scale * (OFFSETS[:, None] - 1 / 64)

        def sample(values, positions):
            normal, across = np.broadcast_arrays(positions, tangent[None, :])
            y, x = (across, normal) if vertical_side else (normal, across)
            return sample_grid(values, y, x)

        gradients = [sample(channel, inner) - sample(channel, outer) for channel in np.moveaxis(chroma, -1, 0)]
        foreground = sample(mask, inner)
        measures = np.stack((np.abs(gradients[0]), np.hypot(*gradients[1:]),
                             foreground - sample(mask, outer), foreground))
        chunks = (measures, *np.split(measures, 4, axis=-1))
        profiles.append(np.stack([chunk.mean(axis=-1) for chunk in chunks]).ravel())
    return np.concatenate(profiles).astype(np.float32)


def extract_profiles(photos, rows, boxes, colour):
    features = np.empty((len(rows), PROFILE_WIDTH), dtype=np.float32)
    for i, (row, box) in enumerate(zip(rows, boxes, strict=True)):
        with Image.open(image_path(photos, row)) as photo:
            features[i] = edge_features(photo, box, colour)
    return features


def training_batch(photos, colour, winners, iou, start, rows):
    stop = start + len(rows)
    keep = np.flatnonzero(iou[start:stop] >= TRAIN_MIN_IOU)
    boxes = winners[start:stop][keep]
    chosen = [rows[i] for i in keep]
    truth = truth_corners(np.asarray([row.box for row in chosen], dtype=float).reshape(-1, 4))
    targets = (truth - boxes) / edge_scales(boxes)
    return {"features": extract_profiles(photos, chosen, boxes, colour),
            "targets": np.clip(targets, -MAX_EDGE_SHIFT, MAX_EDGE_SHIFT)}


def training_winners(art, clean, fourth, candidates):
    meta = json.loads((art / "track_a_meta_ranker_25k/run.json").read_text())
    verifier = Random(SEED).sample(clean, meta["verifier_photos"])
    verifier_ids = {row.image_id for row in verifier}
    ranker = Random(SEED + 1).sample([row for row in clean if row.image_id not in verifier_ids], meta["training_photos"])
    seen = {row.user_id for row in verifier + ranker}
    training = Random(SEED + 2).sample([row for row in clean if row.user_id not in seen], TRAIN_PHOTOS)
    ids = hashlib.sha256("\n".join(row.image_id for row in training).encode()).hexdigest()
    if ids != json.loads((fourth / "run.json").read_text())["training_ids"]:
        raise ValueError("The cached winners use a different person-held-out training split.")
    files = sorted((candidates / "training").glob("*.npz"))
    if not files:
        raise FileNotFoundError("Experiment 10's cross-fitted fourth-pass cache is required.")
    winners, scores = (read_arrays(files, name)[:, 0] for name in ("boxes", "iou"))
    available = scores >= 0
    truth = truth_corners(np.asarray([row.box for row in training]))
    np.testing.assert_allclose(ious_for_boxes(winners[available], truth[available]), scores[available],
                               rtol=0, atol=1e-12)
    return training, winners, scores, files


def run(args):
    art, root = args.artifacts, args.output_dir
    _, _, _, clean, _, tuning, test, _ = training_plan(args.data_dir, art)
    fourth = art / "track_a_fourth_pass"
    candidates = art / "track_a_fourth_pass_rerank"
    training, winners, iou, files = training_winners(art, clean, fourth, candidates)
    colour_path = art / "track_a_full/model.joblib"
    tune_files = sorted((fourth / "tuning").glob("*.npz"))
    saved_path = fourth / "predictions.csv"
    sources = [args.data_dir / "train.csv", colour_path, fourth / "run.json", fourth / "tuning_metrics.json",
               candidates / "run.json", saved_path, *files, *tune_files]
    config = {"schema": 1, "strengths": list(STRENGTHS), "source_sha256": [digest(path) for path in sources]}
    manifest = root / "run.json"
    if manifest.exists() and json.loads(manifest.read_text()) != config:
        raise ValueError("The fifth-pass checkpoints use different inputs.")
    save_json(manifest, config)

    photos = args.data_dir / "photos/train"
    colour = joblib.load(colour_path)["colour"]
    batches = feature_shards(root, "training", training, args.workers,
                             partial(training_batch, photos, colour, winners, iou))
    targets = read_arrays(batches, "targets")
    if not len(targets):
        raise ValueError("No person-held-out winners met the training overlap threshold.")
    with threadpool_limits(limits=args.workers, user_api="openmp"):
        model = fit_edge_models(root / "edge_models", batches, targets)
    score = partial(evaluate_batch, photos, colour, model, extract=extract_profiles)

    reference = json.loads((fourth / "tuning_metrics.json").read_text())
    index = json.loads((fourth / "run.json").read_text())["strengths"].index(reference["selected_strength"])
    tune_boxes = read_arrays(tune_files, "boxes")[:, index]
    old = read_arrays(tune_files, "scores")[:, index]
    tunes = feature_shards(root, "tuning", tuning, args.workers, partial(score, tune_boxes, STRENGTHS))
    values = read_arrays(tunes, "scores")
    np.testing.assert_allclose(values[:, 0], old, rtol=0, atol=1e-12)
    averaged = values.mean(axis=0)
    choice = int(averaged.argmax())
    compared = choice or 1 + int(averaged[1:].argmax())
    report = {
        "training_photos": len(training), "training_users": len({row.user_id for row in training}),
        "training_winners": len(targets), "features": PROFILE_WIDTH, "tuning_photos": len(tuning),
        "selected_strength": STRENGTHS[choice], "compared_strength": STRENGTHS[compared],
        "tuning_by_strength": dict(zip(STRENGTHS, averaged.tolist(), strict=True)),
    }
    save_json(root / "tuning_metrics.json", report)
    print(json.dumps(report, indent=2), flush=True)

    saved = load_predictions(saved_path)
    by_id = {row.image_id: row for row in test}
    rows = [by_id[row["image_id"]] for row in saved]
    if len(rows) != 2000 or len({row.image_id for row in rows}) != 2000 or any(
        row.user_id != item["user_id"] for row, item in zip(rows, saved, strict=True)
    ):
        raise ValueError("The fourth-pass test identities differ.")
    boxes = np.asarray([[float(row[field]) for field in COORDINATES] for row in saved])
    tests = feature_shards(root, "test", rows, args.workers, partial(score, boxes, (0.0, STRENGTHS[compared])))
    write_test(root, rows, tests, report, [float(row["refined_iou"]) for row in saved])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    parser.add_argument("--data-dir", type=Path, default=Path("dataset/track_a_data"))
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.output_dir is None:
        args.output_dir = args.artifacts / "track_a_fifth_pass"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args)


if __name__ == "__main__":
    main()
