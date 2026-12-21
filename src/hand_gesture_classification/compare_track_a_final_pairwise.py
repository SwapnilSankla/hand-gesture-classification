"""Compare a photo-grouped pairwise ranker with the frozen 2× context blend."""

import argparse
import csv
import fcntl
import json
from functools import partial
from pathlib import Path
from random import Random

import joblib
import numpy as np
import xgboost as xgb
from PIL import Image
from scipy.stats import rankdata

from .compare_track_a_edge_refinement import EDGES, digest, truth_corners
from .compare_track_a_final_crop_blend import TUNING_PHOTOS, WEIGHTS, add_context, advance, load_edges
from .compare_track_a_refined_crops import SCORER_TRAIN_PHOTOS, full_model_candidates, crop_features, read_arrays
from .compare_track_a_rerankers import mean_gain_interval, summarize
from .data import read_annotations, split_by_person
from .refine_track_a_boxes import ious_for_boxes
from .rerank_track_a import person_fold_assignments
from .rerank_track_a_rectangles import load_predictions
from .train_track_a import image_path
from .train_track_a_full import SEED, SHARD_PHOTOS, feature_shards, save_json, saved_test_rows


RELEVANCE_STEPS = 20
MAX_BIN = 64
ROUNDS = 120
TOP_K = 5
SCORE_NAMES = ("context_blend", "pairwise_blend", "best_available")


class PhotoGroups(xgb.DataIter):
    def __init__(self, feature_paths, candidate_root=None):
        super().__init__(release_data=True)
        self.feature_paths = feature_paths
        self.candidate_root = candidate_root
        self.reset()

    def reset(self):
        self.index = 0

    def next(self, input_data):
        if self.index >= len(self.feature_paths):
            return False
        path = self.feature_paths[self.index]
        with np.load(path) as shard:
            features, targets = (shard[key] for key in ("final_crop", "targets"))
            if self.candidate_root is None:
                groups = shard["owners"]
            else:
                with np.load(self.candidate_root / path.name) as candidates:
                    groups = candidates["owners"][:len(targets)]
                    np.testing.assert_array_equal(shard["weights"], candidates["weights"][:len(targets)])
        start = int(path.stem)
        if len(groups) != len(targets) or np.any((groups < start) | (groups >= start + SHARD_PHOTOS)) or np.any(groups[1:] < groups[:-1]):
            raise ValueError(f"Rows in {path.name} do not form valid photo groups.")
        relevance = np.minimum(RELEVANCE_STEPS, np.floor(targets * RELEVANCE_STEPS)).astype(np.uint8)
        input_data(data=features, label=relevance, qid=groups)
        self.index += 1
        return True


class FitProgress(xgb.callback.TrainingCallback):
    def after_iteration(self, model, epoch, evals_log):
        if (epoch + 1) % 20 == 0:
            print(f"  Fitted {epoch + 1}/{ROUNDS} pairwise trees.", flush=True)
        return False


def fit_pairwise(path, training, candidate_root, workers):
    if not path.is_file():
        print("Binning cached candidate features by photo.", flush=True)
        matrix = xgb.QuantileDMatrix(PhotoGroups(training, candidate_root), max_bin=MAX_BIN, nthread=workers)
        groups = matrix.get_uint_info("group_ptr")
        print(f"Fitting pairwise ranking on {matrix.num_row():,} candidates in {len(groups) - 1:,} photos.", flush=True)
        model = xgb.train(
            {
                "objective": "rank:pairwise", "tree_method": "hist", "max_bin": MAX_BIN, "max_depth": 5,
                "eta": 0.08, "seed": SEED, "nthread": workers, "lambdarank_pair_method": "topk",
                "lambdarank_num_pair_per_sample": TOP_K,
            },
            matrix, num_boost_round=ROUNDS, callbacks=[FitProgress()],
        )
        temp = path.with_name("pairwise.tmp.ubj")
        model.save_model(temp)
        temp.replace(path)
    model = xgb.Booster()
    model.load_model(path)
    model.set_param({"nthread": 1})
    return model


def score_batch(photos, models, fold_by_user, context, existing_weight, pairwise, weights, _start, rows):
    scores = np.zeros((len(rows), len(weights) + 1))
    for index, row in enumerate(rows):
        model, edges = models[0 if fold_by_user is None else fold_by_user[row.user_id]]
        with Image.open(image_path(photos, row)) as photo:
            candidates = full_model_candidates(photo, model)
            if candidates is None:
                continue
            _, vectors, original, first = candidates
            features, = crop_features(photo, (first,), vectors, model["colour"])
            final, features = advance(photo, first, features, vectors, model["colour"], edges)
            features = add_context(photo, final, features, vectors, model["colour"])
        existing = model["ranker"].predict_proba(original)[:, 1] + existing_weight * np.clip(context.predict(features), 0, 1)
        margin = pairwise.inplace_predict(features)
        percentile = (rankdata(margin, method="average") - 1) / max(1, len(margin) - 1)
        chosen = (existing[:, None] + percentile[:, None] * weights).argmax(axis=0)
        ious = ious_for_boxes(final, truth_corners(np.asarray(row.box)))
        scores[index] = (*ious[chosen], ious.max())
    return {"scores": scores}


def write_report(root, saved, reference, scores, tuning, weight, training_count):
    ids = [(row["image_id"], row["user_id"]) for row in saved]
    if ids != [(row["image_id"], row["user_id"]) for row in reference]:
        raise ValueError("The saved context run uses a different test manifest.")
    expected = [[float(row["context_blend"]), float(row["best_available"])] for row in reference]
    np.testing.assert_allclose(scores[:, [0, -1]], expected, atol=1e-12, rtol=1e-10)
    users = [row["user_id"] for row in saved]
    report = {
        "training_photos": SCORER_TRAIN_PHOTOS,
        "training_candidates": training_count,
        "tuning_photos": len(tuning),
        "tuning_mean_iou": dict(zip(map(str, WEIGHTS), tuning[:, :-1].mean(axis=0).tolist(), strict=True)),
        "pairwise_weight": weight,
        "test_photos": len(saved),
        "test_users": len(set(users)),
        **{name: summarize(values) for name, values in zip(SCORE_NAMES, scores.T, strict=True)},
        "mean_iou_gain_ci_95_by_user": mean_gain_interval(scores[:, 1] - scores[:, 0], users, SEED),
    }
    temp = root / "predictions.csv.tmp"
    with temp.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("image_id", "user_id", *SCORE_NAMES))
        writer.writerows((*identity, *values) for identity, values in zip(ids, scores, strict=True))
    temp.replace(root / "predictions.csv")
    save_json(root / "metrics.json", report)
    print(json.dumps(report, indent=2), flush=True)


def run(args):
    art, root = args.artifacts, args.output_dir
    full, folds_first, second, third, tight, context = (art / name for name in (
        "track_a_full", "track_a_refined_crops", "track_a_edge_refinement", "track_a_edge_refinement_third",
        "track_a_final_crop_blend", "track_a_final_crop_context",
    ))
    reference_config = json.loads((context / "run.json").read_text())
    reference_metrics = json.loads((context / "metrics.json").read_text())
    base = reference_config["three_pass"]
    annotations = args.data_dir / "train.csv"
    full_path, test_path = full / "model.joblib", full / "predictions.csv"
    first_paths = [folds_first / f"refiner_fold_{fold + 1}.joblib" for fold in range(3)]
    second_dirs = [third / f"second_pass_fold_{fold + 1}" for fold in range(3)]
    third_dirs = [tight / f"third_pass_fold_{fold + 1}" for fold in range(3)]
    ranker_paths = [full / f"ranker_fold_{fold + 1}.joblib" for fold in range(3)]
    detector_path = full / "detectors.joblib"
    input_paths = (detector_path, *ranker_paths, *(d / f"{e}.joblib" for d in second_dirs for e in EDGES))
    if (
        digest(annotations) != base["data"]["annotations_sha256"]
        or digest(full_path) != base["model_sha256"]
        or digest(test_path) != base["test_sha256"]
        or [digest(p) for p in first_paths] != base["fold_refiner_sha256"]
        or [digest(p) for p in input_paths] != reference_config["fold_input_sha256"]
        or [digest(d / f"{e}.joblib") for d in third_dirs for e in EDGES] != reference_config["tight_fold_sha256"]
        or [digest(second / f"{e}.joblib") for e in EDGES] != base["second_pass_sha256"]
        or [digest(third / f"{e}.joblib") for e in EDGES] != reference_config["third_sha256"]
    ):
        raise ValueError("The input models or data differ from the 2× context run.")
    context_path = context / "final_crop.joblib"
    score_path = context / "predictions.csv"
    config = {
        "reference": reference_config, "context_model_sha256": digest(context_path),
        "context_predictions_sha256": digest(score_path), "context_weight": reference_metrics["selected_weight"],
        "relevance_steps": RELEVANCE_STEPS, "top_k": TOP_K, "rounds": ROUNDS, "max_bin": MAX_BIN,
    }
    run_path = root / "run.json"
    if run_path.exists() and json.loads(run_path.read_text()) != config:
        raise ValueError("The output directory contains checkpoints from a different experiment.")
    save_json(run_path, config)
    train, test = split_by_person(list(read_annotations(annotations)), test_size=0.2, seed=SEED)
    train = Random(SEED).sample(train, len(train))
    training = train[:SCORER_TRAIN_PHOTOS]
    people = {row.user_id for row in training}
    tuning = Random(SEED).sample([row for row in train if row.user_id not in people], TUNING_PHOTOS)
    training_paths = [
        context / "training" / f"{start:06d}.npz" for start in range(0, len(training), SHARD_PHOTOS)
    ]
    pairwise = fit_pairwise(root / "pairwise.ubj", training_paths, full / "candidates", args.workers)
    training_count = len(read_arrays(training_paths, "targets"))
    model = joblib.load(full_path)
    context_ranker = joblib.load(context_path)
    detectors = joblib.load(detector_path)
    fold_by_user = {
        row.user_id: int(fold) for row, fold in zip(train, person_fold_assignments(train, SEED), strict=True)
    }
    fold_models = tuple(
        (
            model | {"detector": detectors[i + 1], "ranker": joblib.load(ranker_paths[i]), "refiners": joblib.load(first_paths[i])},
            (load_edges(second_dirs[i]), load_edges(third_dirs[i])),
        )
        for i in range(3)
    )
    photos = args.data_dir / "photos/train"
    original_weight = reference_metrics["selected_weight"]
    tuning_files = feature_shards(root, "tuning", tuning, args.workers, partial(
        score_batch, photos, fold_models, fold_by_user, context_ranker, original_weight, pairwise, np.asarray(WEIGHTS),
    ))
    tuning_scores = read_arrays(tuning_files, "scores")
    baseline_tuning = read_arrays(sorted((context / "tuning").glob("*.npz")), "scores")
    np.testing.assert_allclose(
        tuning_scores[:, [0, -1]], baseline_tuning[:, [WEIGHTS.index(original_weight), -1]], atol=1e-12, rtol=1e-10,
    )
    weight = WEIGHTS[int(tuning_scores[:, :-1].mean(axis=0).argmax())]
    print(f"Selected pairwise blend weight {weight:g} on the tuning users.", flush=True)
    saved = saved_test_rows(test, test_path)
    by_id = {row.image_id: row for row in test}
    rows = [by_id[row["image_id"]] for row in saved]
    inference = ((model, (load_edges(second), load_edges(third))),)
    scored = feature_shards(root, "test", rows, args.workers, partial(
        score_batch, photos, inference, None, context_ranker, original_weight, pairwise, np.asarray((0.0, weight)),
    ))
    write_report(root, saved, load_predictions(score_path), read_arrays(scored, "scores"), tuning_scores, weight, training_count)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("dataset/track_a_data"))
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if args.output_dir is None:
        args.output_dir = args.artifacts / "track_a_final_pairwise"
    if args.workers < 1:
        parser.error("The number of workers must be positive.")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args)


if __name__ == "__main__":
    main()
