"""Refit the context reranker on held-out boosted detector proposals."""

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
from threadpoolctl import threadpool_limits

from .compare_track_a_boosted_detector import BOOST_PARAMS, ROUNDS, fit_detector
from .compare_track_a_context_detector_rerank import candidate_shard, score_batch
from .compare_track_a_detector_context import TRAIN_PHOTOS
from .compare_track_a_edge_refinement import EDGES, digest
from .compare_track_a_final_crop_blend import TUNING_PHOTOS, WEIGHTS, load_edges
from .compare_track_a_fused_shortlist import fused_shortlist_trial
from .compare_track_a_refined_crops import fit_scorer, read_arrays
from .compare_track_a_rerankers import mean_gain_interval, summarize
from .data import read_annotations, split_by_person
from .rerank_track_a import person_fold_assignments
from .rerank_track_a_rectangles import load_predictions
from .train_track_a_full import SHARD_PHOTOS, SEED, feature_shards, fit_ranker, mine_ranker_negatives, save_json, saved_test_rows
from .track_a_expanded_window_bank import expanded_window_shard
from .track_a_selection_trials import selection_trial


def cache_files(folder):
    return sorted(folder.glob("*.npz"))


def load_detector(path):
    model = xgb.Booster()
    model.load_model(path)
    model.set_param({"nthread": 1})
    return model


def detector_score_trial(root, saved, rows, tuning, test_args, tuning_args, workers, tune_only):
    previous = load_predictions(root / "predictions.csv")
    prior_metrics = json.loads((root / "metrics.json").read_text())
    baseline_weight = prior_metrics["selected_weight"]
    output = root / "detector_score"
    output.mkdir(exist_ok=True)
    metadata = {
        "blend_sha256": digest(root / "predictions.csv"), "baseline_weight": baseline_weight,
        "classifier_sha256": digest(root / "ranker.joblib"), "scorer_sha256": digest(root / "final_crop.joblib"),
        "detector_weight_grid": list(WEIGHTS),
    }
    configuration = output / "run.json"
    if configuration.exists() and json.loads(configuration.read_text()) != metadata:
        raise ValueError("The detector-score cache belongs to a different blend.")
    save_json(configuration, metadata)
    tune_files = feature_shards(output, "tuning", tuning, workers, partial(
        score_batch, *tuning_args, np.asarray(WEIGHTS), fixed_blend=baseline_weight,
    ))
    tune = read_arrays(tune_files, "scores")
    previous_tuning = read_arrays(cache_files(root / "tuning"), "scores")
    np.testing.assert_allclose(tune[:, [0, -1]], previous_tuning[:, [WEIGHTS.index(baseline_weight), -1]],
                               atol=1e-12, rtol=1e-10)
    weight = WEIGHTS[int(tune[:, :-1].mean(axis=0).argmax())]
    print(f"Selected extra detector-score weight {weight:g} on the separate tuning users.", flush=True)
    tuning_metrics = {
        "detector_training_photos": prior_metrics["detector_training_photos"], "detector_weight": weight,
        "tuning_photos": len(tuning),
        "tuning_mean_iou": dict(zip(map(str, WEIGHTS), tune[:, :-1].mean(axis=0).tolist(), strict=True)),
    }
    save_json(output / "tuning_metrics.json", tuning_metrics)
    if tune_only:
        return
    ids = [(row["image_id"], row["user_id"]) for row in saved]
    if ids != [(row["image_id"], row["user_id"]) for row in previous]:
        raise ValueError("The saved blend uses a different test manifest.")
    expected = np.asarray([[float(row["boosted_blend"]), float(row["best_available"])] for row in previous])
    if weight == 0.0:
        scores = expected[:, [0, 0, 1]]
    else:
        files = feature_shards(output, "test", rows, workers, partial(
            score_batch, *test_args, np.asarray((0.0, weight)), fixed_blend=baseline_weight,
        ))
        scores = read_arrays(files, "scores")
        np.testing.assert_allclose(scores[:, [0, -1]], expected, atol=1e-12, rtol=1e-10)
    columns = ("existing_boosted_blend", "with_detector_rank", "best_available")
    metrics = tuning_metrics | {
        "test_photos": len(saved),
        **{key: summarize(overlaps) for key, overlaps in zip(columns, scores.T, strict=True)},
        "mean_iou_gain_ci_95_by_user": mean_gain_interval(scores[:, 1] - scores[:, 0], [user for _, user in ids], SEED),
    }
    temp = output / "predictions.csv.tmp"
    with temp.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("image_id", "user_id", *columns))
        writer.writerows((*identity, *values) for identity, values in zip(ids, scores, strict=True))
    temp.replace(output / "predictions.csv")
    save_json(output / "metrics.json", metrics)
    print(json.dumps(metrics, indent=2), flush=True)


def write_report(root, saved, svm, scored, tuning, weight, boxes, detector_photos, detector_windows,
                 prior=None, *, training_photos=TRAIN_PHOTOS, reference=None):
    ids = [(row["image_id"], row["user_id"]) for row in saved]
    if ids != [(row["image_id"], row["user_id"]) for row in svm]:
        raise ValueError("The saved context blend uses a different test manifest.")
    new, best = scored.T
    existing = np.asarray([float(row["new_detector_blend"]) for row in svm])
    users = [row["user_id"] for row in saved]
    metrics = {
        "detector_training_photos": detector_photos, "detector_training_windows": detector_windows,
        "reranker_training_photos": training_photos, "reranker_training_candidates": boxes,
        "tuning_photos": len(tuning), "test_photos": len(saved), "test_users": len(set(users)),
        "tuning_mean_iou": dict(zip(map(str, WEIGHTS), tuning[:, :-1].mean(axis=0).tolist(), strict=True)),
        "selected_weight": weight,
        "context_svm_blend": summarize(existing), "boosted_blend": summarize(new), "best_available": summarize(best),
        "mean_iou_vs_context_svm_ci_95_by_user": mean_gain_interval(new - existing, users, SEED),
    }
    columns = ("context_svm_blend", "boosted_blend", "best_available")
    scores = np.column_stack((existing, new, best))
    if prior is not None:
        if ids != [(row["image_id"], row["user_id"]) for row in prior]:
            raise ValueError("The saved 10,000-photo boosted run uses a different test manifest.")
        small, small_best = np.asarray([[float(row[k]) for k in ("boosted_blend", "best_available")] for row in prior]).T
        metrics |= {
            "pilot_boosted_blend": summarize(small), "pilot_best_available": summarize(small_best),
            "mean_iou_vs_pilot_ci_95_by_user": mean_gain_interval(new - small, users, SEED),
        }
        columns = (*columns, "pilot_boosted_blend", "pilot_best_available")
        scores = np.column_stack((scores, small, small_best))
    if reference is not None:
        if ids != [(row["image_id"], row["user_id"]) for row in reference]:
            raise ValueError("The full-detector reference uses a different test manifest.")
        old, old_best = np.asarray([[float(row[key]) for key in ("boosted_blend", "best_available")]
                                    for row in reference]).T
        np.testing.assert_allclose(best, old_best, atol=1e-12, rtol=1e-10)
        old_hits, new_hits = old >= 0.5, new >= 0.5
        metrics |= {
            "reference_reranker": summarize(old),
            "mean_iou_vs_reference_ci_95_by_user": mean_gain_interval(new - old, users, SEED),
            "reference_misses_recovered": int(np.sum(~old_hits & new_hits)),
            "reference_hits_lost": int(np.sum(old_hits & ~new_hits)),
        }
        columns = (*columns, "reference_reranker")
        scores = np.column_stack((scores, old))
    temp = root / "predictions.csv.tmp"
    with temp.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("image_id", "user_id", *columns))
        writer.writerows((*identity, *values) for identity, values in zip(ids, scores, strict=True))
    temp.replace(root / "predictions.csv")
    save_json(root / "metrics.json", metrics)
    print(json.dumps(metrics, indent=2), flush=True)


def run(args):
    art, root = args.artifacts, args.output_dir
    full, second, third, pilot, boosted, svm = (art / name for name in (
        "track_a_full", "track_a_edge_refinement", "track_a_edge_refinement_third",
        "track_a_detector_context", "track_a_boosted_detector", "track_a_context_detector_rerank",
    ))
    run_config = json.loads((svm / "run.json").read_text())
    boost_config = json.loads((boosted / "run.json").read_text())
    base = run_config["pilot"]["reference"]
    annotation = args.data_dir / "train.csv"
    model_path = full / "model.joblib"
    test_path = full / "predictions.csv"
    detector_path = boosted / "boosted_detector.ubj"
    first_paths = [art / "track_a_refined_crops" / f"refiner_fold_{fold + 1}.joblib" for fold in range(3)]
    second_dirs = [third / f"second_pass_fold_{fold + 1}" for fold in range(3)]
    third_dirs = [art / "track_a_final_crop_blend" / f"third_pass_fold_{fold + 1}" for fold in range(3)]
    if (
        boost_config["detector_pilot"] != run_config["pilot"]
        or (boost_config["boost_params"], boost_config["rounds"]) != (BOOST_PARAMS, ROUNDS)
        or digest(annotation) != base["data"]["annotations_sha256"]
        or digest(model_path) != base["model_sha256"] or digest(test_path) != base["test_sha256"]
        or [digest(p) for p in first_paths] != base["fold_refiner_sha256"]
        or [digest(d / f"{e}.joblib") for d in second_dirs for e in EDGES] != run_config["fold_second_sha256"]
        or [digest(d / f"{e}.joblib") for d in third_dirs for e in EDGES] != run_config["fold_third_sha256"]
        or [digest(second / f"{e}.joblib") for e in EDGES] != base["second_pass_sha256"]
        or [digest(third / f"{e}.joblib") for e in EDGES] != run_config["pilot"]["third_refiner_sha256"]
    ):
        raise ValueError("The frozen test split, models or refiners differ from the previous runs.")
    train, test = split_by_person(list(read_annotations(annotation)), test_size=0.2, seed=SEED)
    training = Random(SEED).sample(train, TRAIN_PHOTOS)
    permutation = Random(SEED).sample(train, len(train))
    training_folds = person_fold_assignments(permutation, SEED)
    fold_by_user = {row.user_id: int(fold) for row, fold in zip(permutation, training_folds, strict=True)}
    people = {row.user_id for row in training}
    tuning = Random(SEED).sample([row for row in train if row.user_id not in people], TUNING_PHOTOS)
    settings_path = root / "run.json"
    metadata = {
        "frozen_context_run": run_config, "boosted_pilot": boost_config,
        "svm_predictions_sha256": digest(svm / "predictions.csv"),
        "boosted_pilot_sha256": digest(detector_path), "boosted_predictions_sha256": digest(boosted / "predictions.csv"),
        "training_photos": TRAIN_PHOTOS, "tuning_photos": TUNING_PHOTOS, "weight_grid": list(WEIGHTS),
    }
    if args.full_training:
        miner_paths = [
            (pilot / "initial_hog.joblib", pilot / "initial_context.joblib"),
            *((svm / f"preliminary_hog_{i + 1}.joblib", svm / f"preliminary_context_{i + 1}.joblib") for i in range(3)),
        ]
        metadata |= {
            "detector_training_photos": len(train),
            "frozen_miner_sha256": [digest(path) for pair in miner_paths for path in pair],
        }
    reference = None
    reusable = {}
    if args.reranker_training_photos > TRAIN_PHOTOS:
        reference = art / "track_a_boosted_rerank_full"
        if json.loads((reference / "run.json").read_text()) != metadata:
            raise ValueError("The saved full detector uses a different split or pipeline.")
        detector_path = reference / "boosted_detector.ubj"
        fold_paths = [reference / f"boosted_fold_{fold + 1}.ubj" for fold in range(3)]
        tuning_people = {row.user_id for row in tuning}
        original_ids = {row.image_id for row in training}
        eligible = [row for row in permutation if row.user_id not in tuning_people and row.image_id not in original_ids]
        needed = args.reranker_training_photos - len(training)
        if needed > len(eligible):
            raise ValueError(f"Only {len(training) + len(eligible):,} photos are eligible after excluding tuning users.")
        training.extend(eligible[:needed])
        metadata |= {
            "training_photos": len(training),
            "reference_predictions_sha256": digest(reference / "predictions.csv"),
            "frozen_boosted_detectors_sha256": [digest(path) for path in (detector_path, *fold_paths)],
        }
        reusable = {start: reference / "candidates" / f"{start:06d}.npz"
                    for start in range(0, TRAIN_PHOTOS - SHARD_PHOTOS + 1, SHARD_PHOTOS)}
        if not all(path.is_file() for path in reusable.values()):
            raise ValueError("The full-detector reference candidate cache is incomplete.")
        print(f"Training the reranker on {len(training):,} photos while holding out all {len(tuning_people):,} tuning users.",
              flush=True)
    folds = np.asarray([fold_by_user[row.user_id] for row in training])
    if settings_path.exists() and json.loads(settings_path.read_text()) != metadata:
        raise ValueError("The saved blended-booster checkpoints belong to a different run.")
    save_json(settings_path, metadata)
    photos = args.data_dir / "photos/train"
    files = cache_files(svm / "detector_features") + cache_files(svm / "detector_negatives")
    if reference is not None:
        detector = load_detector(detector_path)
        detectors = tuple(load_detector(path) for path in fold_paths)
        detector_windows = json.loads((reference / "metrics.json").read_text())["detector_training_windows"]
    elif args.full_training:
        pilot_ids = {row.image_id for row in training}
        extra = [row for row in permutation if row.image_id not in pilot_ids]
        expanded_folds = np.asarray([fold_by_user[row.user_id] for row in (*training, *extra)])
        miners = tuple(tuple(joblib.load(path) for path in pair) for pair in miner_paths)
        added = feature_shards(root, "expanded_windows", extra, args.workers, partial(
            expanded_window_shard, photos, expanded_folds, miners,
        ))
        if args.prepare_only:
            return
        final_files = cache_files(pilot / "initial_features") + cache_files(pilot / "mined_negatives") + added
        detector, detector_windows = fit_detector(root / "boosted_detector.ubj", final_files, args.workers,
                                                  folds=expanded_folds, excluded=-1, external=args.external_memory)
        files += added
        detectors = tuple(
            fit_detector(root / f"boosted_fold_{i + 1}.ubj", files, args.workers,
                         folds=expanded_folds, excluded=i, external=args.external_memory)[0] for i in range(3)
        )
    else:
        detector = load_detector(detector_path)
        detector_windows = json.loads((boosted / "metrics.json").read_text())["training_windows"]
        detectors = tuple(
            fit_detector(root / f"boosted_fold_{i + 1}.ubj", files, args.workers, folds=folds, excluded=i)[0]
            for i in range(3)
        )
    model = joblib.load(model_path)
    settings, colour = model["settings"], model["colour"]
    fold_refiners = tuple(
        (joblib.load(path), (load_edges(second_dirs[i]), load_edges(third_dirs[i])))
        for i, path in enumerate(first_paths)
    )
    candidates = feature_shards(root, "candidates", training, args.workers, partial(
        candidate_shard, photos, detectors, folds, settings, colour, fold_refiners,
    ), reusable=reusable)
    rankers = tuple(fit_ranker(root, f"ranker_fold_{i + 1}", candidates, folds, i) for i in range(3))
    mined = mine_ranker_negatives(root, candidates, folds, rankers, args.workers)
    ranker = fit_ranker(root, "ranker", candidates, folds, mined=mined)
    targets, weights = (read_arrays(candidates, key) for key in ("targets", "weights"))
    with threadpool_limits(limits=args.workers, user_api="openmp"):
        context = fit_scorer(root, "final_crop", candidates, targets, weights)
    tune_refiners = {row.user_id: fold_refiners[fold_by_user[row.user_id]] for row in tuning}
    tune_detectors = {row.user_id: detectors[fold_by_user[row.user_id]] for row in tuning}
    saved = saved_test_rows(test, test_path)
    by_id = {row.image_id: row for row in test}
    rows = [by_id[row["image_id"]] for row in saved]
    refiner = (model["refiners"], (load_edges(second), load_edges(third)))
    tune_args = (photos, tune_detectors, settings, colour, tune_refiners, ranker, context)
    test_args = (photos, detector, settings, colour, refiner, ranker, context)
    if args.detector_score_blend:
        detector_score_trial(root, saved, rows, tuning, test_args, tune_args, args.workers, args.tune_only)
        return
    if args.selection_trials:
        selection_trial(root, saved, rows, tuning, test_args, tune_args, args.workers, args.tune_only)
        return
    if args.fused_shortlist:
        fused_shortlist_trial(root, saved, rows, tuning, test_args, tune_args, args.workers)
        return
    tune_files = feature_shards(root, "tuning", tuning, args.workers, partial(
        score_batch, *tune_args, np.asarray(WEIGHTS),
    ))
    tune_scores = read_arrays(tune_files, "scores")
    weight = WEIGHTS[int(tune_scores[:, :-1].mean(axis=0).argmax())]
    print(f"Selected blend weight {weight:g} on the separate tuning users.", flush=True)
    score_files = feature_shards(root, "test", rows, args.workers, partial(
        score_batch, *test_args, np.array([weight]),
    ))
    scored = read_arrays(score_files, "scores")
    prior = None
    if args.full_training:
        prior = load_predictions(args.pilot_dir / "predictions.csv")
    else:
        expected = load_predictions(boosted / "predictions.csv")
        if [row["image_id"] for row in saved] != [row["image_id"] for row in expected]:
            raise ValueError("The boosted detector pilot uses a different test manifest.")
        np.testing.assert_allclose(scored[:, -1], [float(row["boosted_context_best_refined"]) for row in expected],
                                   atol=1e-12, rtol=1e-10)
    write_report(root, saved, load_predictions(svm / "predictions.csv"), scored, tune_scores,
                 weight, len(targets), len(train) if args.full_training else TRAIN_PHOTOS, detector_windows, prior,
                 training_photos=len(training),
                 reference=load_predictions(reference / "predictions.csv") if reference is not None else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("dataset/track_a_data"))
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--pilot-dir", type=Path)
    parser.add_argument("--full-training", action="store_true", help="Train the boosted detector on the complete split.")
    parser.add_argument("--reranker-training-photos", type=int, default=TRAIN_PHOTOS,
                        help="Extend the reranker sample using the completed full-data detector.")
    parser.add_argument("--prepare-only", action="store_true", help="Stop after caching the additional detector windows.")
    parser.add_argument("--external-memory", action="store_true", help="Keep the full detector's quantized matrix on disk.")
    comparison = parser.add_mutually_exclusive_group()
    comparison.add_argument("--detector-score-blend", action="store_true", help="Evaluate adding the boosted detector's rank to the saved blend.")
    comparison.add_argument("--selection-trials", action="store_true", help="Compare final-box rules on the completed expanded reranker.")
    comparison.add_argument("--fused-shortlist", action="store_true", help="Rescore the top five fused boxes in a completed fusion run.")
    parser.add_argument("--tune-only", action="store_true", help="Tune the comparison without evaluating the test photos.")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if args.reranker_training_photos < TRAIN_PHOTOS:
        parser.error(f"The reranker needs at least {TRAIN_PHOTOS:,} photos.")
    expanded_reranker = args.reranker_training_photos > TRAIN_PHOTOS
    if expanded_reranker and (not args.full_training or args.prepare_only or args.detector_score_blend):
        parser.error("The expanded reranker requires --full-training without other experiment modes.")
    if args.pilot_dir is None:
        args.pilot_dir = args.artifacts / "track_a_boosted_rerank"
    if args.output_dir is None:
        name = "track_a_boosted_rerank_full" if args.full_training else "track_a_boosted_rerank"
        if expanded_reranker:
            name += f"_{args.reranker_training_photos}"
        args.output_dir = args.artifacts / name
    if expanded_reranker and args.output_dir.resolve() == (args.artifacts / "track_a_boosted_rerank_full").resolve():
        parser.error("Use a separate output directory for the expanded reranker.")
    if args.prepare_only and not args.full_training:
        parser.error("--prepare-only requires --full-training.")
    if args.full_training and args.output_dir.resolve() == args.pilot_dir.resolve():
        parser.error("Use a separate output directory for the full-data run.")
    if args.detector_score_blend and not (args.output_dir / "metrics.json").exists():
        parser.error("Complete the corresponding boosted blend before running this comparison.")
    if args.selection_trials and (not expanded_reranker or not (args.output_dir / "metrics.json").is_file()):
        parser.error("--selection-trials requires a completed expanded reranker.")
    if args.fused_shortlist and (not expanded_reranker or not (args.output_dir / "vote_fusion/metrics.json").is_file()):
        parser.error("--fused-shortlist requires a completed box fusion run on the expanded reranker.")
    if args.tune_only and not (args.detector_score_blend or args.selection_trials):
        parser.error("--tune-only requires a score comparison mode.")
    if args.workers < 1:
        parser.error("The number of workers must be positive.")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args)


if __name__ == "__main__":
    main()
