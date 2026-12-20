"""Learn a common IoU score for the same-budget HOG and raw-contour shortlist."""

import argparse
import csv
import fcntl
import json
from functools import partial
from pathlib import Path
from random import Random

import joblib
import numpy as np
from PIL import Image
from threadpoolctl import threadpool_limits

from .color_contours import ContourSettings
from .compare_track_a_contour_proposals import CONTOUR_LIMIT, contour_vectors, ranked_contours, retained_hog_indices
from .compare_track_a_edge_refinement import EDGES, digest, truth_corners
from .compare_track_a_final_crop_blend import add_context, advance, load_edges
from .compare_track_a_refined_crops import SCORER_TRAIN_PHOTOS, crop_features, fit_scorer, full_model_candidates, read_arrays
from .compare_track_a_rerankers import mean_gain_interval, summarize
from .data import read_annotations, split_by_person
from .full_track_a_candidates import REFINER_FEATURES
from .refine_track_a_boxes import anchor_corners, ious_for_boxes
from .rerank_track_a import person_fold_assignments
from .rerank_track_a_rectangles import ASPECT_RATIOS, load_predictions, rectangular_proposals
from .train_track_a import image_path
from .train_track_a_contours import fit_contour_ranker
from .train_track_a_full import SEED, feature_shards, save_json, save_model, saved_test_rows


COLUMNS = ("existing", "mixed", "hog_oracle", "mixed_oracle", "picked_contour", "budget", "contours")


def source_features(features, scores, *, contour=False):
    empty = np.zeros(len(scores), dtype=np.float32)
    if contour:
        return np.column_stack((features, np.ones_like(empty), empty, scores)).astype(np.float32)
    return np.column_stack((features, empty, scores, empty)).astype(np.float32)


def raw_contour_features(photo, contours, scores, square_boxes, square_vectors, colour):
    vectors = contour_vectors(photo, contours, square_boxes, square_vectors)
    tight, = crop_features(photo, (contours,), vectors, colour)
    return source_features(add_context(photo, contours, tight, vectors, colour), scores, contour=True)


def training_shard(cache, context_cache, photos, colour, contour_settings, folds, fold_models, start, rows):
    name = f"{start:06d}.npz"
    with np.load(cache / name) as source, np.load(context_cache / name) as context:
        end = np.searchsorted(source["owners"], start + len(rows))
        owners = source["owners"][:end]
        square_mask = source["square"][:end]
        vectors = source["features"][:end]
        features, targets, weights = (context[key] for key in ("final_crop", "targets", "weights"))
        np.testing.assert_array_equal(weights, source["weights"][:end])
        if len(features) != len(owners):
            raise ValueError(f"The saved HOG crops and proposals differ at training photo {start}.")
    hog_scores = np.empty(len(owners))
    for fold, (_, hog_ranker) in enumerate(fold_models):
        include = folds[owners] == fold
        if np.any(include):
            hog_scores[include] = hog_ranker.predict_proba(vectors[include])[:, 1]
    keep = np.ones(len(owners), dtype=bool)
    contour_features, contour_targets = [], []
    bounds = np.searchsorted(owners, np.arange(start, start + len(rows) + 1))
    for index, row in enumerate(rows):
        group = slice(bounds[index], bounds[index + 1])
        if group.start == group.stop:
            continue
        original = vectors[group, :REFINER_FEATURES]
        squares = original[square_mask[group]]
        anchors = squares[:, -5:-1].astype(np.float64)
        square_boxes = anchor_corners(anchors)
        rectangles, _, _ = rectangular_proposals(anchors)
        raw_hog = np.concatenate((square_boxes, rectangles))
        count = len(squares)
        rank = np.tile(np.arange(count), 1 + len(ASPECT_RATIOS))
        with Image.open(image_path(photos, row)) as photo:
            contours, scores = ranked_contours(
                photo, contour_settings, fold_models[folds[start + index]][0], raw_hog,
                min(CONTOUR_LIMIT, len(rectangles)),
            )
            if not len(contours):
                continue
            contour_features.append(raw_contour_features(photo, contours, scores, square_boxes, squares, colour))
        kept = np.zeros(len(raw_hog), dtype=bool)
        kept[retained_hog_indices(count, rank, len(contours))] = True
        # Cached rectangles are sampled. Map each back to its full shortlist slot.
        slots = original[:, -6].astype(np.intp) + count * np.where(
            square_mask[group], 0, np.where(original[:, -1] < 1, 1, 2),
        )
        keep[group] = kept[slots]
        contour_targets.append(ious_for_boxes(contours, truth_corners(np.asarray(row.box))))
    hog = source_features(features[keep], hog_scores[keep])
    extra = np.concatenate(contour_features) if contour_features else np.empty((0, hog.shape[1]), dtype=np.float32)
    extra_targets = np.concatenate(contour_targets) if contour_targets else np.empty(0)
    return {
        "mixed": np.concatenate((hog, extra)),
        "targets": np.concatenate((targets[keep], extra_targets)),
        "weights": np.r_[weights[keep], np.ones(len(extra))],
        "contour_count": np.array([len(extra)]),
    }


def score_batch(photos, model, edges, settings, contour_ranker, previous, blend_weight, mixed_ranker, _start, rows):
    scores = np.zeros((len(rows), len(COLUMNS)))
    for index, row in enumerate(rows):
        with Image.open(image_path(photos, row)) as photo:
            found = full_model_candidates(photo, model)
            if found is None:
                continue
            raw, vectors, original, first = found
            budget = len(raw)
            squares = budget // (1 + len(ASPECT_RATIOS))
            features, = crop_features(photo, (first,), vectors, model["colour"])
            final, features = advance(photo, first, features, vectors, model["colour"], edges)
            final_features = add_context(photo, final, features, vectors, model["colour"])
            contours, scores_from_contours = ranked_contours(
                photo, settings, contour_ranker, raw, min(CONTOUR_LIMIT, budget - squares),
            )
            keep = retained_hog_indices(squares, vectors[:, -6], len(contours))
            hog_probabilities = model["ranker"].predict_proba(original)[:, 1]
            mixed_features = source_features(final_features[keep], hog_probabilities[keep])
            if len(contours):
                extra = raw_contour_features(
                    photo, contours, scores_from_contours, raw[:squares], vectors[:squares], model["colour"],
                )
                mixed_features = np.concatenate((mixed_features, extra))
        truth = truth_corners(np.asarray(row.box))
        hog_iou = ious_for_boxes(final, truth)
        mixed_iou = np.concatenate((hog_iou[keep], ious_for_boxes(contours, truth)))
        existing_score = hog_probabilities + blend_weight * np.clip(previous.predict(final_features), 0, 1)
        winner = int(mixed_ranker.predict(mixed_features).argmax())
        scores[index] = (
            hog_iou[existing_score.argmax()], mixed_iou[winner], hog_iou.max(), mixed_iou.max(),
            winner >= len(keep), budget, len(contours),
        )
    return {"scores": scores}


def report(root, saved, old, proposals, scores, train_size, targets, contour_count):
    ids = [(row["image_id"], row["user_id"]) for row in saved]
    for baseline in (old, proposals):
        if ids != [(row["image_id"], row["user_id"]) for row in baseline]:
            raise ValueError("The saved results use a different test manifest.")
    np.testing.assert_allclose(scores[:, 0], [float(r["context_blend"]) for r in old], atol=1e-12, rtol=1e-10)
    np.testing.assert_allclose(
        scores[:, 2:4], [[float(r["hog"]), float(r["mixed_raw_contours"])] for r in proposals], atol=1e-12, rtol=1e-10,
    )
    old_iou, new, hog_oracle, mixed_oracle, picked, _, _ = scores.T
    recoverable = (hog_oracle < 0.5) & (mixed_oracle >= 0.5)
    contour_hit = (picked > 0) & (new >= 0.5)
    users = [row["user_id"] for row in saved]
    result = {
        "training_photos": train_size, "training_boxes": len(targets), "training_contours": int(contour_count),
        "test_photos": len(saved), "test_users": len(set(users)),
        **{key: summarize(values) for key, values in zip(COLUMNS[:4], scores[:, :4].T, strict=True)},
        "contours_picked": int(picked.sum()),
        "contour_picks_at_iou_0_5": int(contour_hit.sum()),
        "recoverable_photos": int(recoverable.sum()),
        "recoveries_selected": int((recoverable & contour_hit).sum()),
        "mean_iou_gain_ci_95_by_user": mean_gain_interval(new - old_iou, users, SEED),
    }
    temp = root / "predictions.csv.tmp"
    with temp.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("image_id", "user_id", *COLUMNS))
        writer.writerows((*identity, *values) for identity, values in zip(ids, scores, strict=True))
    temp.replace(root / "predictions.csv")
    save_json(root / "metrics.json", result)
    print(json.dumps(result, indent=2), flush=True)


def run(args):
    art, root = args.artifacts, args.output_dir
    full, second, third = (art / name for name in (
        "track_a_full", "track_a_edge_refinement", "track_a_edge_refinement_third",
    ))
    context, contour, proposals = (art / name for name in (
        "track_a_final_crop_context", "track_a_contour_stages", "track_a_contour_proposals",
    ))
    annotations = args.data_dir / "train.csv"
    full_path, test_path = full / "model.joblib", full / "predictions.csv"
    settings_path = contour / "metrics.json"
    contour_path = contour / "model.joblib"
    context_config = json.loads((context / "run.json").read_text())
    proposal_config = json.loads((proposals / "run.json").read_text())
    base = proposal_config["base"]
    if (
        context_config["three_pass"] != base
        or digest(annotations) != base["data"]["annotations_sha256"]
        or digest(full_path) != base["model_sha256"]
        or digest(test_path) != base["test_sha256"]
        or digest(contour_path) != proposal_config["contour_ranker_sha256"]
        or digest(settings_path) != proposal_config["contour_settings_sha256"]
        or [digest(third / f"{edge}.joblib") for edge in EDGES] != proposal_config["third_refiner_sha256"]
        or [digest(second / f"{edge}.joblib") for edge in EDGES] != base["second_pass_sha256"]
    ):
        raise ValueError("The mixed reranker inputs differ from the saved proposal comparison.")
    context_path = context / "final_crop.joblib"
    ranker_paths = [full / f"ranker_fold_{fold + 1}.joblib" for fold in range(3)]
    config = {
        "proposals": proposal_config,
        "context_sha256": digest(context_path), "context_predictions_sha256": digest(context / "predictions.csv"),
        "proposals_predictions_sha256": digest(proposals / "predictions.csv"),
        "hog_fold_sha256": [digest(path) for path in ranker_paths],
        "scorer_training_photos": SCORER_TRAIN_PHOTOS,
    }
    run_config = root / "run.json"
    if run_config.exists() and json.loads(run_config.read_text()) != config:
        raise ValueError("The output contains checkpoints for a different mixed shortlist.")
    save_json(run_config, config)
    train, test = split_by_person(list(read_annotations(annotations)), test_size=0.2, seed=SEED)
    contour_train = Random(SEED).sample(train, SCORER_TRAIN_PHOTOS)
    training_order = Random(SEED).sample(train, len(train))
    training = training_order[:SCORER_TRAIN_PHOTOS]
    folds = person_fold_assignments(training_order, SEED)
    fold_by_user = {row.user_id: fold for row, fold in zip(training_order, folds, strict=True)}
    photos = args.data_dir / "photos/train"
    settings = ContourSettings(**json.loads(settings_path.read_text())["selected_settings"])
    fold_models = []
    for fold, path in enumerate(ranker_paths):
        checkpoint = root / f"contour_fold_{fold + 1}.joblib"
        if not checkpoint.exists():
            eligible = [row for row in contour_train if fold_by_user[row.user_id] != fold]
            print(f"Fitting contour selector {fold + 1} on {len(eligible):,} training photos.", flush=True)
            model, _ = fit_contour_ranker(photos, eligible, settings, args.workers, SEED)
            save_model(checkpoint, model)
        fold_models.append((joblib.load(checkpoint), joblib.load(path)))
    model = joblib.load(full_path)
    shards = feature_shards(root, "training", training, args.workers, partial(
        training_shard, full / "candidates", context / "training", photos, model["colour"], settings, folds, fold_models,
    ))
    targets, weights = (read_arrays(shards, key) for key in ("targets", "weights"))
    with threadpool_limits(limits=args.workers, user_api="openmp"):
        reranker = fit_scorer(root, "mixed", shards, targets, weights)
    saved = saved_test_rows(test, test_path)
    by_id = {row.image_id: row for row in test}
    rows = [by_id[row["image_id"]] for row in saved]
    blend_weight = json.loads((context / "metrics.json").read_text())["selected_weight"]
    test_shards = feature_shards(root, "test", rows, args.workers, partial(
        score_batch, photos, model, (load_edges(second), load_edges(third)), settings, joblib.load(contour_path),
        joblib.load(context_path), blend_weight, reranker,
    ))
    report(
        root, saved, load_predictions(context / "predictions.csv"), load_predictions(proposals / "predictions.csv"),
        read_arrays(test_shards, "scores"), len(training), targets, read_arrays(shards, "contour_count").sum(),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("dataset/track_a_data"))
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if args.output_dir is None:
        args.output_dir = args.artifacts / "track_a_mixed_reranker"
    if args.workers < 1:
        parser.error("The number of workers must be positive.")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args)


if __name__ == "__main__":
    main()
