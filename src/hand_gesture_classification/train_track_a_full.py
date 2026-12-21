"""Train Track A on the full person-disjoint training split with disk checkpoints."""

import argparse
import csv
import fcntl
import hashlib
import json
from collections.abc import Callable, Iterator
from functools import partial
from pathlib import Path
from random import Random

import joblib
import numpy as np
from joblib import Parallel, delayed, parallel_config
from scipy.optimize import minimize
from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_limits

from .color_contours import ContourSettings
from .compare_track_a_rerankers import mean_gain_interval, score_photos, summarize
from .data import HandAnnotation, read_annotations, split_by_person
from .full_track_a_candidates import (
    DiskBackedRanker,
    candidate_features,
    mine_ranker_shard,
    rank_data,
    refiner_data,
)
from .refine_track_a_boxes import fit_refiners
from .rerank_track_a import mine_for_folds, person_fold_assignments
from .train_track_a import aligned_features_for_photo, initial_features


SEED = 42
SHARD_PHOTOS = 256


def write_checkpoint(path: Path, write: Callable) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as output:
        write(output)
    temporary.replace(path)


def save_arrays(path: Path, **arrays: np.ndarray) -> None:
    write_checkpoint(path, lambda output: np.savez(output, **arrays))


def save_json(path: Path, value: dict) -> None:
    write_checkpoint(path, lambda output: output.write((json.dumps(value, indent=2) + "\n").encode()))


def feature_shards(
    root: Path, name: str, rows: list[HandAnnotation], workers: int, build: Callable,
    reusable: dict[int, Path] | None = None, *, start_offset: int = 0,
) -> list[Path]:
    folder = root / name
    folder.mkdir(exist_ok=True)
    starts = range(start_offset, start_offset + len(rows), SHARD_PHOTOS)
    reusable = reusable or {}
    paths = [reusable.get(start, folder / f"{start:06d}.npz") for start in starts]
    missing = [
        (start, path) for start, path in zip(starts, paths, strict=True) if not path.is_file()
    ]
    print(f"{name}: {len(paths) - len(missing)}/{len(paths)} shards already saved.", flush=True)
    with parallel_config(backend="loky", inner_max_num_threads=1):
        with Parallel(n_jobs=workers, return_as="generator_unordered", batch_size=1) as parallel:
            completed = parallel(
                delayed(build_shard)(path, start, rows[start - start_offset:start - start_offset + SHARD_PHOTOS], build)
                for start, path in missing
            )
            for index, _ in enumerate(completed, start=1):
                if index % 10 == 0 or index == len(missing):
                    print(f"  {name}: {len(paths) - len(missing) + index}/{len(paths)} shards saved.", flush=True)
    return paths


def build_shard(path: Path, start: int, rows: list[HandAnnotation], build: Callable) -> None:
    save_arrays(path, **build(start, rows))


def detector_features(photos: Path, start: int, rows: list[HandAnnotation]) -> dict:
    features, labels, owners = [], [], []
    for index, row in enumerate(rows, start=start):
        original, targets = initial_features(photos, [row], Random(SEED + index))
        aligned = aligned_features_for_photo(photos, row)
        features.extend(original)
        features.extend(aligned)
        labels.extend(targets)
        labels.extend([1] * len(aligned))
        owners.extend([index] * (len(original) + len(aligned)))
    return {
        "features": np.stack(features),
        "labels": np.asarray(labels, dtype=np.int8),
        "owners": np.asarray(owners, dtype=np.int32),
    }


def save_model(path: Path, model: object) -> None:
    write_checkpoint(path, lambda output: joblib.dump(model, output))


def mine_detector_features(
    photos: Path, detectors: tuple, folds: np.ndarray, start: int, rows: list[HandAnnotation],
) -> dict:
    features, owners, models = [], [], []
    for index, row in enumerate(rows, start=start):
        # Model zero uses all training people. Models 1–3 leave out one fold each.
        eligible = [model for model in range(len(detectors)) if model != folds[index] + 1]
        windows = mine_for_folds(photos, row, tuple(detectors[model] for model in eligible))
        for model, negatives in zip(eligible, windows, strict=True):
            features.extend(negatives)
            owners.extend([index] * len(negatives))
            models.extend([model] * len(negatives))
    return {
        "features": np.asarray(features, dtype=np.float32).reshape(-1, detectors[0].n_features_in_),
        "labels": np.full(len(features), -1, dtype=np.int8),
        "owners": np.asarray(owners, dtype=np.int32),
        "models": np.asarray(models, dtype=np.int8),
    }


def svm_blocks(
    base: list[Path], negatives: list[Path], folds: np.ndarray, model: int,
) -> Iterator[tuple[np.lib.npyio.NpzFile, np.ndarray, np.ndarray]]:
    for path in base:
        with np.load(path) as shard:
            labels = shard["labels"] * 2 - 1
            included = model != folds[shard["owners"]] + 1
            yield shard, labels, included
    for path in negatives:
        with np.load(path) as shard:
            yield shard, shard["labels"], model == shard["models"]


def fit_detector(
    path: Path, base: list[Path], negatives: list[Path], folds: np.ndarray, model: int,
    initial: LinearSVC | None, feature_count: int | None = None,
) -> LinearSVC:
    if path.is_file():
        print(f"Resuming with {path.name}.", flush=True)
        return joblib.load(path)
    with np.load(base[0]) as shard:
        width = feature_count or shard["features"].shape[1]
    counts = np.zeros(2, dtype=np.int64)
    for _, labels, include in svm_blocks(base, negatives, folds, model):
        counts += np.bincount((labels[include] > 0).astype(np.intp), minlength=2)
    if np.any(counts == 0):
        raise ValueError("The linear SVM needs both positive and negative training windows.")
    scale = int(counts.sum())
    weight = np.asarray(0.01 * scale / (2 * counts), dtype=np.float32)

    def objective(params: np.ndarray) -> tuple[float, np.ndarray]:
        # LinearSVC's balanced L2-regularized squared hinge loss, including its
        # synthetic (regularized) intercept. Shards bound the working set.
        coeff = np.asarray(params, dtype=np.float32)
        value = 0.5 * np.dot(params, params)
        gradient = params.copy()
        for shard, labels, include in svm_blocks(base, negatives, folds, model):
            if not labels.size:
                continue
            features = shard["features"][:, :width]
            margin = features @ coeff[:-1] + coeff[-1]
            residual = np.maximum(0, 1 - labels * margin)
            weights = weight[(labels > 0).astype(np.intp)] * include
            value += np.sum(weights * residual ** 2, dtype=np.float64)
            derivative = -2 * labels * residual * weights
            gradient[:-1] += features.T @ derivative
            gradient[-1] += derivative.sum(dtype=np.float64)
        return value / scale, gradient / scale

    start = np.zeros(width + 1) if initial is None else np.r_[initial.coef_[0], initial.intercept_]
    resume_path = path.with_suffix(".optimizer.npz")
    if resume_path.is_file():
        with np.load(resume_path) as resume:
            start = resume["params"]
    print(f"Fitting {path.name} from disk on {scale:,} windows.", flush=True)
    steps = 0

    def progress(params: np.ndarray) -> None:
        nonlocal steps
        steps += 1
        if steps % 10 == 0:
            save_arrays(resume_path, params=params)
            print(f"  {path.name}: {steps} optimizer steps.", flush=True)

    with threadpool_limits(limits=1, user_api="blas"):
        result = minimize(
            objective, start, jac=True, method="L-BFGS-B", callback=progress,
            options={"maxiter": 350, "maxcor": 20, "ftol": 2e-9, "gtol": 1e-6},
        )
    if not result.success:
        raise RuntimeError(f"{path.name}: optimizer stopped after {steps} steps: {result.message}")
    print(f"  {path.name}: converged after {steps} steps.", flush=True)
    fitted = LinearSVC(C=0.01, class_weight="balanced", random_state=SEED)
    fitted.coef_ = result.x[:-1][None, :].copy()
    fitted.intercept_ = result.x[-1:].copy()
    fitted.classes_ = np.array([0, 1])
    fitted.n_features_in_ = width
    fitted.n_iter_ = steps
    save_model(path, fitted)
    resume_path.unlink(missing_ok=True)
    return fitted


def fit_detectors(
    path: Path, base: list[Path], negatives: list[Path], folds: np.ndarray,
    workers: int, initial: tuple = (),
) -> tuple[LinearSVC, ...]:
    if path.is_file():
        print(f"Resuming with {path.name}.", flush=True)
        return joblib.load(path)
    # Independent optimizers keep each fold's stopping and step sizes independent
    # of the people excluded from it, including in the preliminary fit.
    with parallel_config(backend="loky", inner_max_num_threads=1):
        detectors = tuple(Parallel(n_jobs=min(workers, 4))(
            delayed(fit_detector)(
                path.with_name(f"{path.stem}_{model}.joblib"), base, negatives, folds,
                model, initial[model] if initial else None,
            )
            for model in range(4)
        ))
    save_model(path, detectors)
    return detectors


def saved_test_rows(test: list[HandAnnotation], manifest: Path) -> list[dict]:
    allowed = {row.image_id: row.user_id for row in test}
    with manifest.open(encoding="utf-8", newline="") as source:
        saved = list(csv.DictReader(source))
    if len(saved) != 2000 or len({row["image_id"] for row in saved}) != 2000 or any(
        allowed.get(row["image_id"]) != row["user_id"] for row in saved
    ):
        raise ValueError("The manifest must record 2,000 distinct photos from the person-held-out split.")
    return saved


def fit_ranker(
    root: Path, name: str, features: list[Path], folds: np.ndarray,
    excluded: int | None = None, mined: list[Path] | None = None,
) -> DiskBackedRanker:
    checkpoint = root / f"{name}.joblib"
    if checkpoint.exists():
        print(f"Resuming with {checkpoint.name}.", flush=True)
        return joblib.load(checkpoint)
    scratch = root / "ranker_matrix.npy"
    matrix, positive, weights = rank_data(features, scratch, folds, excluded, mined or [])
    if not np.any(positive) or np.all(positive):
        raise ValueError("The ranker requires both positive and negative candidate boxes.")
    print(f"Fitting {name} on {len(matrix):,} candidates.", flush=True)
    model = DiskBackedRanker(max_iter=120, min_samples_leaf=40, early_stopping=False, random_state=SEED, verbose=1)
    with threadpool_limits(limits=6, user_api="openmp"):
        model.fit(matrix, positive, sample_weight=weights)
    save_model(checkpoint, model)
    del matrix
    scratch.unlink()
    return model


def fit_box_refiners(root: Path, features: list[Path]) -> tuple:
    checkpoint = root / "refiners.joblib"
    if checkpoint.exists():
        print(f"Resuming with {checkpoint.name}.", flush=True)
        return joblib.load(checkpoint)
    scratch = root / "refiner_matrix.npy"
    matrix, targets = refiner_data(features, scratch)
    print(f"Fitting four box corrections on {len(matrix):,} candidates.", flush=True)
    with threadpool_limits(limits=6, user_api="openmp"):
        models = fit_refiners(matrix, targets, SEED)
    save_model(checkpoint, models)
    del matrix
    scratch.unlink()
    return models


def mine_ranker_negatives(root: Path, files: list[Path], folds: np.ndarray, rankers: tuple, workers: int) -> list[Path]:
    folder = root / "ranker_negatives"
    folder.mkdir(exist_ok=True)
    paths = [folder / file.name for file in files]
    missing = [(file, path) for file, path in zip(files, paths, strict=True) if not path.exists()]
    print(f"ranker_negatives: {len(paths) - len(missing)}/{len(paths)} shards already saved.", flush=True)
    with parallel_config(backend="loky", inner_max_num_threads=1):
        with Parallel(n_jobs=workers, return_as="generator") as parallel:
            results = parallel(delayed(mine_ranker_shard)(file, folds, rankers) for file, _ in missing)
            for (_, path), mistakes in zip(missing, results, strict=True):
                save_arrays(path, rows=mistakes)
    return paths


def score_test_shard(
    score_args: tuple, _start: int, rows: list[HandAnnotation],
) -> dict:
    return {"scores": np.asarray(score_photos(rows, *score_args))}


def report_comparison(
    root: Path, scores: np.ndarray, saved: list[dict], train_size: int, mined: int,
) -> None:
    full, best = scores.T
    previous = np.asarray([float(row["hard_negative_iou"]) for row in saved])
    users = [row["user_id"] for row in saved]
    metrics = {
        "training_photos": train_size,
        "test_photos": len(saved),
        "test_users": len(set(users)),
        "mined_ranking_negatives": mined,
        "train_10000": summarize(previous),
        "train_full": summarize(full),
        "best_refined_candidate_full": summarize(best),
        "mean_iou_gain_ci_95_by_user": mean_gain_interval(full - previous, users, SEED),
    }
    temporary = root / "predictions.csv.tmp"
    with temporary.open("w", encoding="utf-8", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(("image_id", "user_id", "train_10000_iou", "train_full_iou", "best_refined_iou"))
        writer.writerows(
            (row["image_id"], row["user_id"], old, new, ceiling)
            for row, old, new, ceiling in zip(saved, previous, full, best, strict=True)
        )
    temporary.replace(root / "predictions.csv")
    save_json(root / "metrics.json", metrics)
    print(json.dumps(metrics, indent=2), flush=True)


def run(args: argparse.Namespace) -> None:
    annotations = args.data_dir / "train.csv"
    train, test = split_by_person(list(read_annotations(annotations)), test_size=0.2, seed=SEED)
    train = Random(SEED).sample(train, len(train))
    saved = saved_test_rows(test, args.test_manifest)
    folders = args.output_dir
    metadata = {
        "version": 1,
        "seed": SEED,
        "shard_photos": SHARD_PHOTOS,
        "train_photos": len(train),
        "annotations_sha256": hashlib.sha256(annotations.read_bytes()).hexdigest(),
        "test_manifest_sha256": hashlib.sha256(args.test_manifest.read_bytes()).hexdigest(),
    }
    config = folders / "run.json"
    if config.exists() and json.loads(config.read_text()) != metadata:
        raise ValueError("The existing checkpoints belong to a different run. Use another output directory.")
    save_json(config, metadata)
    photos = args.data_dir / "photos/train"
    base = feature_shards(folders, "detector_features", train, args.workers, partial(detector_features, photos))
    if args.prepare_only:
        return
    folds = person_fold_assignments(train, SEED)
    initial = fit_detectors(folders / "initial_detectors.joblib", base, [], folds, args.workers)
    negatives = feature_shards(
        folders, "detector_negatives", train, args.workers,
        partial(mine_detector_features, photos, initial, folds),
    )
    detectors = fit_detectors(folders / "detectors.joblib", base, negatives, folds, args.workers, initial)
    if args.detectors_only:
        return

    reference = json.loads(args.shortlist_reference.read_text(encoding="utf-8"))
    settings = {key: reference[key] for key in ("shortlist_limit", "nms_iou", "hog_grid")}
    colour = json.loads(args.colour_reference.read_text(encoding="utf-8"))["colour_settings"]
    rank_config = folders / "box_models.json"
    box_config = {"settings": settings, "colour": colour}
    if rank_config.exists() and json.loads(rank_config.read_text()) != box_config:
        raise ValueError("Existing candidate checkpoints use different ranking settings.")
    save_json(rank_config, box_config)
    contours = ContourSettings(**colour)
    candidates = feature_shards(
        folders, "candidates", train, args.workers,
        partial(candidate_features, photos, detectors, folds, settings, contours, SEED),
    )
    refiners = fit_box_refiners(folders, candidates)
    rankers = tuple(fit_ranker(folders, f"ranker_fold_{fold + 1}", candidates, folds, fold) for fold in range(3))
    mined = mine_ranker_negatives(folders, candidates, folds, rankers, args.workers)
    ranker = fit_ranker(folders, "ranker", candidates, folds, mined=mined)
    save_model(folders / "model.joblib", {
        "detector": detectors[0], "ranker": ranker, "refiners": refiners, "settings": settings, "colour": contours,
    })

    held_out = {row.image_id: row for row in test}
    test_rows = [held_out[row["image_id"]] for row in saved]
    test_args = (photos, detectors[0], settings, (ranker,), refiners, contours)
    test_shards = feature_shards(
        folders, "test_predictions", test_rows, args.workers, partial(score_test_shard, test_args),
    )
    scores = []
    for path in test_shards:
        with np.load(path) as shard:
            scores.append(shard["scores"])
    mined_count = 0
    for path in mined:
        with np.load(path) as shard:
            mined_count += len(shard["rows"])
    report_comparison(folders, np.concatenate(scores), saved, len(train), mined_count)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("dataset/track_a_data"))
    parser.add_argument("--test-manifest", type=Path, default=Path("artifacts/track_a_reranker_comparison_2000/predictions.csv"))
    parser.add_argument("--shortlist-reference", type=Path, default=Path("artifacts/track_a_reranked_top50_nms50/metrics.json"))
    parser.add_argument("--colour-reference", type=Path, default=Path("artifacts/track_a_rectangles_hard_negatives/metrics.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/track_a_full"))
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--prepare-only", action="store_true", help="Stop after caching the original detector features.")
    parser.add_argument("--detectors-only", action="store_true", help="Stop after fitting and checkpointing the detectors.")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("The number of workers must be positive.")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error(f"A training process is already using {args.output_dir}.")
        run(args)


if __name__ == "__main__":
    main()
