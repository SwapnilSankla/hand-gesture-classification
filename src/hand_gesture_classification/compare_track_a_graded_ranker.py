"""Add a graded, photo-grouped vote to the fixed combined Track A pipeline."""

import csv
import json
from functools import partial

import numpy as np
import xgboost as xgb

from .compare_track_a_boosted_detector import TrainingProgress
from .compare_track_a_boosted_rerank import load_detector
from .compare_track_a_edge_refinement import digest
from .compare_track_a_final_crop_blend import WEIGHTS
from .compare_track_a_final_pairwise import MAX_BIN, RELEVANCE_STEPS, PhotoGroups
from .compare_track_a_refined_crops import read_arrays
from .compare_track_a_rerankers import mean_gain_interval, summarize
from .compare_track_a_vote_fusion import paired_threshold
from .rerank_track_a_rectangles import load_predictions
from .train_track_a_full import SEED, feature_shards, save_json


RANK_WEIGHTS = (0.0, 0.0625, 0.125, 0.25, 0.5, 1.0, 2.0, 4.0)
ROUNDS = 120
RANK_PARAMS = {
    "objective": "rank:ndcg", "tree_method": "hist", "max_bin": MAX_BIN, "max_depth": 5, "eta": 0.08,
    "seed": SEED, "ndcg_exp_gain": False, "lambdarank_pair_method": "topk", "lambdarank_num_pair_per_sample": 5,
}
COORDINATES = ("left", "top", "right", "bottom")


def fit_graded(path, candidates, workers, expected_rows, expected_groups):
    if not path.is_file():
        print("Binning cached post-refinement features by photo.", flush=True)
        matrix = xgb.QuantileDMatrix(PhotoGroups(candidates), max_bin=MAX_BIN, nthread=workers)
        trained_rows = matrix.num_row()
        groups = len(matrix.get_uint_info("group_ptr")) - 1
        if (trained_rows, groups) != (expected_rows, expected_groups):
            raise ValueError("Binned data does not match the completed combined candidate cache.")
        print(f"Fitting graded ranking on {trained_rows:,} candidates in {groups:,} photo groups.", flush=True)
        model = xgb.train(
            RANK_PARAMS | {"nthread": workers}, matrix, num_boost_round=ROUNDS,
            callbacks=[TrainingProgress(ROUNDS, "ranking")],
        )
        temp = path.with_name("graded.tmp.ubj")
        model.save_model(temp)
        temp.replace(path)
    return load_detector(path)


def write_test(output, saved, previous, files, tuning):
    identities = [(row["image_id"], row["user_id"]) for row in saved]
    if identities != [(row["image_id"], row["user_id"]) for row in previous]:
        raise ValueError("The saved combined pipeline uses a different test manifest.")
    scores = read_arrays(files, "scores")
    boxes = read_arrays(files, "boxes")
    coverage = read_arrays(files, "coverage")
    counts = read_arrays(files, "counts")
    baseline, graded = scores.T
    np.testing.assert_allclose(baseline, [float(row["combined_iou"]) for row in previous], atol=1e-12, rtol=1e-10)
    np.testing.assert_allclose(boxes[:, 0], [[float(row[key]) for key in COORDINATES] for row in previous],
                               atol=1e-12, rtol=1e-10)
    np.testing.assert_allclose(coverage[:, 1], [float(row["best_refined_iou"]) for row in previous],
                               atol=1e-12, rtol=1e-10)
    np.testing.assert_array_equal(counts, [[int(row[key]) for key in ("hog_proposals", "direct_proposals")]
                                          for row in previous])
    metrics = tuning | {
        "test_photos": len(saved), "reference_mean_iou": float(baseline.mean()), "graded_mean_iou": float(graded.mean()),
        "test_best_refined_mean_iou": float(coverage[:, 1].mean()),
        "test_boxes_changed": int(np.any(boxes[:, 0] != boxes[:, 1], axis=1).sum()),
        "maximum_test_proposals": int(counts.sum(axis=1).max()),
        "mean_iou_gain_ci_95_by_user": mean_gain_interval(graded - baseline, [user for _, user in identities], SEED),
        "iou_at_least_0_5": paired_threshold(baseline, graded, 0.5, label="graded"),
        "iou_at_least_0_75": paired_threshold(baseline, graded, 0.75, label="graded"),
    }
    temp = output / "predictions.csv.tmp"
    with temp.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("image_id", "user_id", "combined_iou", "graded_iou", *COORDINATES))
        writer.writerows(
            (*identity, *ious, *box) for identity, ious, box in zip(identities, scores, boxes[:, 1], strict=True)
        )
    temp.replace(output / "predictions.csv")
    save_json(output / "metrics.json", metrics)
    print(json.dumps(metrics, indent=2), flush=True)


def graded_trial(root, candidates, training, tuning, test, saved, tune_batch, test_batch, fold_by_user,
                 direct_cache, workers):
    output = root / "graded_ranker"
    output.mkdir(exist_ok=True)
    previous_metrics = json.loads((root / "metrics.json").read_text())
    fixed_weight = previous_metrics["selected_blend_weight"]
    config = {
        "source_sha256": {name: digest(root / name) for name in (
            "run.json", "metrics.json", "predictions.csv", "ranker.joblib", "final_crop.joblib",
        )},
        "rank_params": RANK_PARAMS, "rounds": ROUNDS, "relevance_steps": RELEVANCE_STEPS,
        "rank_weights": list(RANK_WEIGHTS),
    }
    configuration = output / "run.json"
    if configuration.exists() and json.loads(configuration.read_text()) != config:
        raise ValueError("The graded checkpoints belong to a different combined pipeline or ranker.")
    save_json(configuration, config)
    trained_rows = previous_metrics["training_candidates"]
    model = fit_graded(output / "graded.ubj", candidates, workers, trained_rows, len(training))

    tune = feature_shards(output, "tuning", tuning, workers, partial(
        tune_batch, RANK_WEIGHTS, fold_by_user, direct_cache, graded_ranker=model, fixed_blend=fixed_weight,
    ))
    tune_scores = read_arrays(tune, "scores")
    means = tune_scores.mean(axis=0)
    prior_tune = read_arrays(sorted((root / "tuning").glob("*.npz")), "scores")
    fixed_column = WEIGHTS.index(fixed_weight)
    np.testing.assert_allclose(tune_scores[:, 0], prior_tune[:, fixed_column], atol=1e-12, rtol=1e-10)
    top = read_arrays(tune, "fixed_top")
    best = int(means.argmax())
    challenger = best or 1 + int(means[1:].argmax())
    tuning_report = {
        "ranker_training_photos": len(training), "ranker_training_candidates": trained_rows,
        "tuning_photos": len(tuning), "fixed_crop_weight": fixed_weight,
        "fixed_ordering_tuning": {
            name: summarize(column) for name, column in zip(("top_1", "top_5", "top_20", "all"), top.T, strict=True)
        },
        "tuning_mean_iou_by_graded_weight": dict(zip(map(str, RANK_WEIGHTS), means.tolist(), strict=True)),
        "selected_graded_weight": RANK_WEIGHTS[best], "compared_graded_weight": RANK_WEIGHTS[challenger],
    }
    save_json(output / "tuning_metrics.json", tuning_report)
    print(f"Tuning selected graded weight {RANK_WEIGHTS[best]:g}; mean IoU {means[best]:.4f} "
          f"vs {means[0]:.4f}. Comparing weight {RANK_WEIGHTS[challenger]:g} on the fixed test photos.", flush=True)

    test_files = feature_shards(output, "test", test, workers, partial(
        test_batch, (0.0, RANK_WEIGHTS[challenger]), fold_by_user, None, graded_ranker=model, fixed_blend=fixed_weight,
    ))
    write_test(output, saved, load_predictions(root / "predictions.csv"), test_files, tuning_report)
