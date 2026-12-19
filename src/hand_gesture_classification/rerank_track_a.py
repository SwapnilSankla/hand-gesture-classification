"""Learn to rerank the top 20 HOG windows using person-held-out predictions."""

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path
from random import Random
from typing import Protocol

import joblib
import numpy as np
from joblib import Parallel, delayed, parallel_config
from numpy.typing import NDArray
from PIL import Image
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.svm import LinearSVC

from .data import HandAnnotation, read_annotations, split_by_person
from .detection import (
    BLOCKS_PER_WINDOW,
    Box,
    ScoredWindow,
    box_iou,
    non_maximum_suppression,
    scan_windows,
    scan_windows_for_models,
)
from .train_track_a import (
    aligned_features_for_photo,
    annotated_box,
    hard_negative_features,
    image_path,
    initial_features,
)


SHORTLIST_SIZE = 20
DEFAULT_NMS_IOU = 0.3


class ScorePredictor(Protocol):
    def predict(self, features: np.ndarray) -> np.ndarray: ...


type BoxRanker = HistGradientBoostingClassifier | ScorePredictor


@dataclass(frozen=True)
class ExpectedIoURanker:
    thresholds: tuple[float, ...]
    classifiers: tuple[HistGradientBoostingClassifier, ...]

    def predict(self, features: np.ndarray) -> np.ndarray:
        """Approximate expected overlap by integrating the threshold probabilities."""
        probabilities = [classifier.predict_proba(features)[:, 1] for classifier in self.classifiers]
        survival = np.column_stack((np.ones(len(features)), *probabilities, np.zeros(len(features))))
        return np.trapezoid(survival, x=(0.0, *self.thresholds, 1.0), axis=1)


def shortlist_sizes(positions: np.ndarray, limit: int = SHORTLIST_SIZE) -> np.ndarray:
    """Recover photo groups from each cached box's zero-based SVM rank."""
    starts = np.flatnonzero(positions == 0)
    if not starts.size or starts[0] != 0:
        raise ValueError("The candidate cache must start with a rank-zero box.")
    ends = np.r_[starts[1:], positions.size]
    sizes = ends - starts
    if np.any(sizes > limit) or any(
        not np.array_equal(positions[start:end], np.arange(end - start))
        for start, end in zip(starts, ends, strict=True)
    ):
        raise ValueError("The cached boxes must contain complete shortlists in SVM rank order.")
    return sizes


def person_fold_assignments(sample: list[HandAnnotation], seed: int) -> np.ndarray:
    signs = [row.sign for row in sample]
    people = np.asarray([row.user_id for row in sample])
    folds = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=seed)
    held_out = np.full(len(sample), -1, dtype=np.int8)
    for fold, (fit, score) in enumerate(folds.split(sample, signs, groups=people)):
        if set(people[fit]) & set(people[score]) or np.any(held_out[score] != -1):
            raise ValueError("The person-grouped folds must score each training photo once.")
        held_out[score] = fold
    if np.any(held_out < 0):
        raise ValueError("A training photo has no held-out detector.")
    return held_out


def best_ranked_index(ranker: BoxRanker, features: np.ndarray) -> int:
    if isinstance(ranker, HistGradientBoostingClassifier):
        scores = ranker.predict_proba(features)[:, 1]
    else:
        scores = ranker.predict(features)
    return int(scores.argmax())


def shortlist(
    photo: Image.Image, detector: LinearSVC, size: int = SHORTLIST_SIZE, nms_iou: float = DEFAULT_NMS_IOU,
) -> list[ScoredWindow]:
    return non_maximum_suppression(scan_windows(photo, detector), iou_threshold=nms_iou, limit=size)


def ranking_features(
    windows: list[ScoredWindow], size: tuple[int, int], hog_grid: int = 3
) -> NDArray[np.float32]:
    """Combine spatial HOG, the SVM margin, and normalized box geometry."""
    width, height = size
    vectors = []
    # The 3 × 3 representation pools across nearby blocks.
    cell_bounds = (0, 2, 5, BLOCKS_PER_WINDOW)
    intervals = list(zip(cell_bounds[:-1], cell_bounds[1:], strict=True))
    for rank, window in enumerate(windows):
        left, top, right, bottom = window.box
        blocks = window.features.reshape(BLOCKS_PER_WINDOW, BLOCKS_PER_WINDOW, 2, 2, 9)
        orientations = blocks.mean(axis=(2, 3))
        if hog_grid == 3:
            spatial_hog = np.concatenate([
                orientations[y0:y1, x0:x1].mean(axis=(0, 1))
                for y0, y1 in intervals for x0, x1 in intervals
            ])
        else:
            spatial_hog = orientations.ravel()
        scalars = np.asarray((
            window.score,
            windows[0].score - window.score,
            rank,
            (left + right) / (2 * width),
            (top + bottom) / (2 * height),
            (right - left) / width,
            (bottom - top) / height,
        ), dtype=np.float32)
        vectors.append(np.concatenate((spatial_hog, scalars)))
    return np.stack(vectors)


def training_window_bank(
    photos: Path, sample: list[HandAnnotation], rng: Random, workers: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    print("Extracting the original hand and background features.", flush=True)
    features, labels = initial_features(photos, sample, rng)
    # Each photo's original feature rows begin with its single positive window.
    starts = [index for index, label in enumerate(labels) if label == 1]
    counts = np.diff([*starts, len(labels)])
    owners = np.repeat(np.arange(len(sample)), counts).tolist()
    print("Extracting scanner-aligned positives for the fold detectors.", flush=True)
    with Parallel(n_jobs=workers, return_as="generator") as parallel:
        aligned = parallel(delayed(aligned_features_for_photo)(photos, row) for row in sample)
        for index, windows in enumerate(aligned):
            features.extend(windows)
            labels.extend([1] * len(windows))
            owners.extend([index] * len(windows))
            if (index + 1) % 1000 == 0:
                print(f"  Processed {index + 1:,}/{len(sample):,} training photos.", flush=True)
    return np.stack(features), np.asarray(labels, dtype=np.int8), np.asarray(owners)


def mine_for_folds(
    photos: Path, row: HandAnnotation, models: tuple[LinearSVC, ...]
) -> list[list[NDArray[np.float32]]]:
    with Image.open(image_path(photos, row)) as photo:
        truth = annotated_box(row, photo.size)
        windows_by_model: list[list[ScoredWindow]] = [[] for _ in models]
        for index, window in scan_windows_for_models(photo, models):
            if box_iou(window.box, truth) < 0.1:
                windows_by_model[index].append(window)
        return [hard_negative_features(windows, truth) for windows in windows_by_model]


def fit_fold_detectors(
    photos: Path,
    sample: list[HandAnnotation],
    held_out: np.ndarray,
    rng: Random,
    seed: int,
    workers: int,
) -> list[LinearSVC]:
    features, labels, owners = training_window_bank(photos, sample, rng, workers)
    fold_ids = tuple(map(int, np.unique(held_out)))
    detectors = []
    for fold in fold_ids:
        print(f"Fitting the first detector for fold {fold + 1}.", flush=True)
        in_fold_train = held_out[owners] != fold
        detector = LinearSVC(C=0.01, class_weight="balanced", random_state=seed)
        detectors.append(detector.fit(features[in_fold_train], labels[in_fold_train]))

    print("Mining hard negatives only from each fold detector's training photos.", flush=True)
    mined: list[list[NDArray[np.float32]]] = [[] for _ in detectors]
    eligible = {fold: tuple(i for i in fold_ids if i != fold) for fold in fold_ids}
    with Parallel(n_jobs=workers, return_as="generator") as parallel:
        photo_results = parallel(
            delayed(mine_for_folds)(photos, row, tuple(detectors[i] for i in eligible[fold]))
            for row, fold in zip(sample, held_out, strict=True)
        )
        for index, (excluded_fold, extras) in enumerate(zip(held_out, photo_results, strict=True), start=1):
            for fold, vectors in zip(eligible[excluded_fold], extras, strict=True):
                mined[fold].extend(vectors)
            if index % 1000 == 0:
                print(f"  Mined {index:,}/{len(sample):,} training photos.", flush=True)

    for fold, detector in enumerate(detectors):
        print(f"Refitting fold {fold + 1} with {len(mined[fold]):,} hard negatives.", flush=True)
        in_fold_train = held_out[owners] != fold
        x_fit = features[in_fold_train]
        y_fit = labels[in_fold_train]
        negatives = mined[fold]
        if negatives:
            x_fit = np.concatenate((x_fit, np.stack(negatives)))
            y_fit = np.concatenate((y_fit, np.zeros(len(negatives), dtype=y_fit.dtype)))
        detector.fit(x_fit, y_fit)
        del x_fit, y_fit
        negatives.clear()
    return detectors


@dataclass(frozen=True)
class FoldCandidates:
    features: NDArray[np.float32] | None
    ious: list[float]
    reference_best_iou: float


def held_out_candidates(
    photos: Path, row: HandAnnotation, detector: LinearSVC, hog_grid: int = 3,
    shortlist_size: int = SHORTLIST_SIZE, nms_iou: float = DEFAULT_NMS_IOU,
) -> FoldCandidates:
    with Image.open(image_path(photos, row)) as photo:
        scanned = list(scan_windows(photo, detector))
        truth = annotated_box(row, photo.size)
        windows = non_maximum_suppression(scanned, iou_threshold=nms_iou, limit=shortlist_size)
        ious = [box_iou(window.box, truth) for window in windows]
        reference_ious = ious
        if nms_iou != DEFAULT_NMS_IOU:
            reference = non_maximum_suppression(scanned, iou_threshold=DEFAULT_NMS_IOU, limit=shortlist_size)
            reference_ious = [box_iou(window.box, truth) for window in reference]
        features = ranking_features(windows, photo.size, hog_grid) if windows else None
        return FoldCandidates(features, ious, max(reference_ious, default=0.0))


@dataclass(frozen=True)
class RankedPrediction:
    image_id: str
    box_xywh: Box
    original_iou: float
    reranked_iou: float
    best_candidate_iou: float
    candidate_count: int


def score_photo(
    photos: Path, row: HandAnnotation, detector: LinearSVC, ranker: BoxRanker, hog_grid: int = 3,
    shortlist_size: int = SHORTLIST_SIZE, nms_iou: float = DEFAULT_NMS_IOU,
) -> RankedPrediction:
    with Image.open(image_path(photos, row)) as photo:
        windows = shortlist(photo, detector, shortlist_size, nms_iou)
        if not windows:
            return RankedPrediction(row.image_id, (0.0, 0.0, 0.0, 0.0), 0.0, 0.0, 0.0, 0)
        chosen = best_ranked_index(ranker, ranking_features(windows, photo.size, hog_grid))
        left, top, right, bottom = windows[chosen].box
        width, height = photo.size
        box = (left / width, top / height, (right - left) / width, (bottom - top) / height)
        truth = annotated_box(row, photo.size)
        overlaps = [box_iou(window.box, truth) for window in windows]
        return RankedPrediction(row.image_id, box, overlaps[0], overlaps[chosen], max(overlaps), len(windows))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("dataset/track_a_data"))
    parser.add_argument("--detector", type=Path, default=Path("artifacts/track_a_10000_aligned/model.joblib"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/track_a_reranked"))
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--objective", choices=("iou", "iou-at-least-half"), default="iou")
    parser.add_argument("--hog-grid", type=int, choices=(3, BLOCKS_PER_WINDOW), default=3)
    parser.add_argument("--shortlist-size", type=int, default=SHORTLIST_SIZE)
    parser.add_argument("--nms-iou", type=float, default=DEFAULT_NMS_IOU)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("The number of workers must be positive.")
    if args.shortlist_size < 1:
        parser.error("The shortlist size must be positive.")
    if not 0 <= args.nms_iou <= 1:
        parser.error("The NMS IoU threshold must be between 0 and 1.")

    seed = 42
    rng = Random(seed)
    detector = joblib.load(args.detector)
    photos = args.data_dir / "photos/train"
    rows = list(read_annotations(args.data_dir / "train.csv"))
    train, test = split_by_person(rows, test_size=0.2, seed=seed)
    sample = rng.sample(train, 10_000)
    test_sample = Random(seed).sample(test, 400)
    people = {row.user_id for row in sample}
    if people & {row.user_id for row in test_sample}:
        raise ValueError("A training person appears in the local test sample.")

    held_out = person_fold_assignments(sample, seed)

    arrays, target_ious = [], []
    fold_best = np.zeros((len(sample), 2))
    with parallel_config(backend="loky", inner_max_num_threads=1):
        fold_detectors = fit_fold_detectors(photos, sample, held_out, rng, seed, args.workers)
        print(f"Generating top-{args.shortlist_size} candidates for held-out people within the training sample.", flush=True)
        with Parallel(n_jobs=args.workers, return_as="generator") as parallel:
            photo_results = parallel(
                delayed(held_out_candidates)(
                    photos, row, fold_detectors[fold], args.hog_grid, args.shortlist_size, args.nms_iou
                )
                for row, fold in zip(sample, held_out, strict=True)
            )
            for index, result in enumerate(photo_results, start=1):
                fold_best[index - 1] = (result.reference_best_iou, max(result.ious, default=0.0))
                if result.features is not None:
                    arrays.append(result.features)
                    target_ious.extend(result.ious)
                if index % 1000 == 0:
                    print(f"  Scored {index:,}/{len(sample):,} fold-held-out photos.", flush=True)
    if not arrays:
        raise ValueError("The fold detectors produced no candidates for reranker training.")

    training_features = np.concatenate(arrays)
    ious = np.asarray(target_ious)
    usable = ious >= 0.5
    classify = args.objective == "iou-at-least-half"
    estimator = HistGradientBoostingClassifier if classify else HistGradientBoostingRegressor
    if classify and np.unique(usable).size != 2:
        raise ValueError("The classifier needs candidates on both sides of IoU 0.5.")
    print(f"Fitting the {args.objective} reranker on {ious.size:,} held-out candidates.", flush=True)
    ranker = estimator(max_iter=120, min_samples_leaf=40, early_stopping=False, random_state=seed)
    ranker.fit(training_features, usable if classify else ious)

    print(f"Scoring {len(test_sample):,} local test photos.", flush=True)
    results = [
        score_photo(photos, row, detector, ranker, args.hog_grid, args.shortlist_size, args.nms_iou)
        for row in test_sample
    ]
    comparisons = {
        "original": [row.original_iou for row in results],
        "reranked": [row.reranked_iou for row in results],
        "best_available": [row.best_candidate_iou for row in results],
    }
    validation = []
    for fold in range(len(fold_detectors)):
        best = fold_best[held_out == fold]
        validation.append({
            "fold": fold + 1,
            "photos": len(best),
            "reference_boxes_at_iou_0_5": int(np.count_nonzero(best[:, 0] >= 0.5)),
            "selected_boxes_at_iou_0_5": int(np.count_nonzero(best[:, 1] >= 0.5)),
            "reference_mean_best_iou": float(best[:, 0].mean()),
            "selected_mean_best_iou": float(best[:, 1].mean()),
        })
    metrics = {
        "seed": seed,
        "train_photos": len(sample),
        "train_people": len(people),
        "folds": len(fold_detectors),
        "fold_scoring_photos": np.bincount(held_out).tolist(),
        "objective": args.objective,
        "hog_grid": args.hog_grid,
        "ranking_features": training_features.shape[1],
        "reranker_training_candidates": len(target_ious),
        "reranker_training_candidates_at_iou_0_5": int(np.count_nonzero(usable)),
        "reranker_training_photos_with_candidates": len(arrays),
        "shortlist_limit": args.shortlist_size,
        "nms_iou": args.nms_iou,
        "fold_candidate_validation": validation,
        "local_test_photos": len(results),
        "missed_detections": sum(row.candidate_count == 0 for row in results),
        "detector": str(args.detector),
    }
    for name, overlaps in comparisons.items():
        metrics[name] = {
            "mean_iou": float(np.mean(overlaps)),
            "fraction_iou_at_least_0_5": float(np.mean(np.asarray(overlaps) >= 0.5)),
        }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(ranker, args.output_dir / "reranker.joblib")
    np.savez(args.output_dir / "training_candidates.npz", features=training_features, ious=ious)
    (args.output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    with (args.output_dir / "local_predictions.csv").open("w", encoding="utf-8", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(["image_id", "x", "y", "w", "h", "original_iou", "reranked_iou", "best_candidate_iou", "candidate_count"])
        writer.writerows(
            (row.image_id, *row.box_xywh, row.original_iou, row.reranked_iou, row.best_candidate_iou, row.candidate_count)
            for row in results
        )
    for name in comparisons:
        result = metrics[name]
        print(f"{name}: mean IoU {result['mean_iou']:.4f}, share at IoU >= 0.5 {result['fraction_iou_at_least_0_5']:.2%}")


if __name__ == "__main__":
    main()
