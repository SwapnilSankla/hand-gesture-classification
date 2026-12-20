"""Add rectangular boxes around fold-held-out HOG windows and score them."""

import argparse
import csv
import json
from dataclasses import asdict
from pathlib import Path
from random import Random

import joblib
import numpy as np
from joblib import Parallel, delayed, parallel_config
from PIL import Image
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier

from .color_contours import ContourSettings, candidate_colour_cues
from .data import HandAnnotation, normalized_box_to_pixels, read_annotations, split_by_person
from .detection import crop_detection_window, hog_blocks
from .refine_track_a_boxes import (
    TRAIN_MIN_IOU,
    anchor_corners,
    cached_box_geometry,
    correction_targets,
    fit_refiners,
    ious_for_boxes,
    refine_boxes,
)
from .rerank_track_a import BoxRanker, ExpectedIoURanker, best_ranked_index, person_fold_assignments, ranking_features, shortlist
from .train_track_a import image_path


ASPECT_RATIOS = (0.67, 1.50)
IOU_THRESHOLDS = (0.10, 0.25, 0.50, 0.75)
HARD_NEGATIVE_WEIGHT = 3.0


def anchors_from_corners(boxes: np.ndarray) -> np.ndarray:
    return np.hstack(((boxes[:, :2] + boxes[:, 2:]) / 2, boxes[:, 2:] - boxes[:, :2]))


def rectangular_proposals(anchors: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vary width-to-height ratio while preserving center and area before clipping."""
    boxes = []
    for ratio in ASPECT_RATIOS:
        adjusted = anchors.copy()
        adjusted[:, 2:] *= np.sqrt((ratio, 1 / ratio))
        boxes.append(np.clip(anchor_corners(adjusted), 0, 1))
    return np.concatenate(boxes), np.tile(np.arange(len(anchors)), len(ASPECT_RATIOS)), np.repeat(ASPECT_RATIOS, len(anchors))


def crop_hog(photo: Image.Image, box: np.ndarray) -> np.ndarray:
    left, top, right, bottom = box
    bounds = normalized_box_to_pixels((left, top, right - left, bottom - top), photo.size)
    return hog_blocks(crop_detection_window(photo, bounds)).mean(axis=(2, 3)).ravel()


def rectangle_features(
    photo: Image.Image, boxes: np.ndarray, seed_features: np.ndarray, ratios: np.ndarray,
) -> np.ndarray:
    anchors = anchors_from_corners(boxes)
    vectors = []
    for box, anchor, seed, ratio in zip(boxes, anchors, seed_features, ratios, strict=True):
        hog = crop_hog(photo, box)
        # Preserve the original seed's margin, margin gap, and rank.
        vectors.append(np.concatenate((hog, seed[-7:-4], anchor, [ratio])))
    return np.asarray(vectors, dtype=np.float32)


def rectangle_training_indices(ious: np.ndarray, seed: int) -> np.ndarray:
    positives = np.flatnonzero(ious >= 0.5)
    near = np.flatnonzero((ious >= TRAIN_MIN_IOU) & (ious < 0.5))
    near = near[np.argsort(-ious[near], kind="stable")[:12]]
    background = np.flatnonzero(ious < TRAIN_MIN_IOU).tolist()
    background = Random(seed).sample(background, min(12, len(background)))
    return np.concatenate((positives, near, np.asarray(background, dtype=np.intp)))


def weighted_rectangle_samples(ious: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Sample negative boxes by overlap band and preserve each band's total weight."""
    rng = Random(seed)
    positives = np.flatnonzero(ious >= 0.5)
    indices = [positives]
    weights = [np.ones(len(positives))]
    for band in ((ious >= TRAIN_MIN_IOU) & (ious < 0.5), ious < TRAIN_MIN_IOU):
        eligible = np.flatnonzero(band).tolist()
        if eligible:
            sampled = rng.sample(eligible, min(12, len(eligible)))
            indices.append(np.asarray(sampled, dtype=np.intp))
            weights.append(np.full(len(sampled), len(eligible) / len(sampled)))
    return np.concatenate(indices), np.concatenate(weights)


def hard_negative_indices(owners: np.ndarray, scores: np.ndarray, positive: np.ndarray) -> np.ndarray:
    """Find top-ranked negatives on photos that also have a positive candidate."""
    order = np.argsort(owners, kind="stable")
    boundaries = np.flatnonzero(np.diff(owners[order])) + 1
    mistakes = []
    for photo_rows in np.split(order, boundaries):
        if positive[photo_rows].any():
            highest = photo_rows[np.argmax(scores[photo_rows])]
            if not positive[highest]:
                mistakes.append(highest)
    return np.asarray(mistakes, dtype=np.intp)


def mine_hard_negatives(
    ranker: HistGradientBoostingClassifier, features: np.ndarray, positive: np.ndarray,
    weights: np.ndarray, owners: np.ndarray, folds: np.ndarray,
) -> tuple[np.ndarray, list[dict]]:
    """Use out-of-fold predictions to upweight ranking mistakes for the final fit."""
    candidate_folds = folds[owners]
    adjusted = weights.copy()
    report = []
    for fold in np.unique(folds):
        held_out = candidate_folds == fold
        training = ~held_out
        rows = np.flatnonzero(held_out)
        ranker_fold = clone(ranker).fit(
            features[training], positive[training], sample_weight=weights[training],
        )
        scores = ranker_fold.predict_proba(features[rows])[:, 1]
        mistakes = rows[hard_negative_indices(owners[rows], scores, positive[rows])]
        adjusted[mistakes] *= HARD_NEGATIVE_WEIGHT
        report.append({
            "fold": int(fold),
            "held_out_photos": int(np.count_nonzero(folds == fold)),
            "mined_candidates": int(mistakes.size),
        })
        print(f"  Fold {fold + 1}: upweighted {mistakes.size:,} top-ranked wrong boxes.", flush=True)
    return adjusted, report


def training_rectangles(
    photos: Path, row: HandAnnotation, seed_features: np.ndarray, anchors: np.ndarray, seed: int,
    weighted: bool = False, colour: ContourSettings | None = None,
) -> tuple[np.ndarray, np.ndarray, float, np.ndarray, np.ndarray | None]:
    boxes, origins, ratios = rectangular_proposals(anchors)
    x, y, w, h = row.box
    ious = ious_for_boxes(boxes, np.asarray((x, y, x + w, y + h)))
    if weighted:
        keep, weights = weighted_rectangle_samples(ious, seed)
    else:
        keep = rectangle_training_indices(ious, seed)
        weights = np.ones(len(keep))
    with Image.open(image_path(photos, row)) as photo:
        features = rectangle_features(photo.convert("L"), boxes[keep], seed_features[origins[keep]], ratios[keep])
        square_cues = None
        if colour is not None:
            cues = candidate_colour_cues(photo, np.concatenate((anchor_corners(anchors), boxes[keep])), colour)
            square_cues, rect_cues = np.split(cues, [len(anchors)])
            features = np.column_stack((features, rect_cues))
    return features, ious[keep], float(ious.max()), weights, square_cues


def load_predictions(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def summarize_fold_coverage(folds: np.ndarray, square_best: np.ndarray, rect_best: np.ndarray) -> list[dict]:
    validation = []
    for fold in range(3):
        mask = folds == fold
        expanded = np.maximum(square_best[mask], rect_best[mask])
        validation.append({
            "fold": fold + 1,
            "photos": int(mask.sum()),
            "square_coverage": int(np.count_nonzero(square_best[mask] >= 0.5)),
            "expanded_coverage": int(np.count_nonzero(expanded >= 0.5)),
            "square_mean_best_iou": float(square_best[mask].mean()),
            "expanded_mean_best_iou": float(expanded.mean()),
        })
    return validation


def expanded_candidates(
    photo: Image.Image, boxes: np.ndarray, square_vectors: np.ndarray, colour: ContourSettings | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rectangles, origins, ratios = rectangular_proposals(anchors_from_corners(boxes))
    rect_vectors = rectangle_features(photo.convert("L"), rectangles, square_vectors[origins], ratios)
    all_boxes = np.concatenate((boxes, rectangles))
    vectors = np.concatenate((
        np.column_stack((square_vectors, np.ones(len(boxes), dtype=np.float32))), rect_vectors,
    ))
    ranking_vectors = vectors
    if colour is not None:
        ranking_vectors = np.column_stack((vectors, candidate_colour_cues(photo, all_boxes, colour)))
    return all_boxes, vectors, ranking_vectors, np.r_[np.ones(len(boxes)), ratios]


def evaluate_models(
    photos: Path, test_sample: list[HandAnnotation], reference: dict, cache_dir: Path, refiner_dir: Path,
    ranker: BoxRanker, refiners: tuple, colour: ContourSettings | None = None,
) -> list[tuple]:
    detector = joblib.load(reference["detector"])
    baseline_ranker = joblib.load(cache_dir / "reranker.joblib")
    baseline_refiners = joblib.load(refiner_dir / "refiner.joblib")
    saved = load_predictions(refiner_dir / "local_predictions.csv")
    if [row.image_id for row in test_sample] != [row["image_id"] for row in saved]:
        raise ValueError("The local test IDs must match the saved baseline.")

    print(f"Scoring fixed square and expanded rectangular proposals on {len(test_sample)} local test photos.", flush=True)
    predictions = []
    for row, prior in zip(test_sample, saved, strict=True):
        with Image.open(image_path(photos, row)) as photo:
            windows = shortlist(photo, detector, reference["shortlist_limit"], reference["nms_iou"])
            if not windows:
                predictions.append((row.image_id, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0))
                continue
            square_vectors = ranking_features(windows, photo.size, reference["hog_grid"])
            boxes = np.asarray([window.box for window in windows]) / (photo.width, photo.height, photo.width, photo.height)
            all_boxes, vectors, ranking_vectors, aspects = expanded_candidates(photo, boxes, square_vectors, colour)
        x, y, w, h = row.box
        truth_box = np.asarray((x, y, x + w, y + h))
        baseline_index = best_ranked_index(baseline_ranker, square_vectors)
        baseline_boxes = refine_boxes(boxes, square_vectors, baseline_refiners)
        baseline_iou = float(ious_for_boxes(baseline_boxes[baseline_index:baseline_index + 1], truth_box)[0])
        if not np.isclose(baseline_iou, float(prior["refined_iou"]), atol=1e-12, rtol=1e-10):
            raise ValueError(f"The fixed square detector does not match for photo {row.image_id}.")
        chosen = best_ranked_index(ranker, ranking_vectors)
        adjusted = refine_boxes(all_boxes, vectors, refiners)
        raw_ious = ious_for_boxes(all_boxes, truth_box)
        refined_ious = ious_for_boxes(adjusted, truth_box)
        predictions.append((row.image_id, *adjusted[chosen], aspects[chosen], baseline_iou, refined_ious[chosen], raw_ious.max(), refined_ious.max()))
    return predictions


def write_results(
    output_dir: Path, ranker: BoxRanker, refiners: tuple, predictions: list[tuple], report: dict,
) -> None:
    report["local_test_photos"] = len(predictions)
    report["rectangles_selected"] = int(np.count_nonzero([row[5] != 1.0 for row in predictions]))
    for index, label in enumerate(("square_baseline", "expanded_model", "best_raw_candidate", "best_refined_candidate"), start=6):
        overlaps = np.asarray([row[index] for row in predictions])
        report[label] = {"mean_iou": float(overlaps.mean()), "fraction_iou_at_least_0_5": float((overlaps >= 0.5).mean())}
        print(f"{label}: mean IoU {overlaps.mean():.4f}, share at IoU ≥ 0.5 {(overlaps >= 0.5).mean():.2%}")

    serialized = json.dumps(report, indent=2) + "\n"
    output_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump({"ranker": ranker, "refiners": refiners}, output_dir / "model.joblib")
    (output_dir / "metrics.json").write_text(serialized, encoding="utf-8")
    with (output_dir / "local_predictions.csv").open("w", encoding="utf-8", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(["image_id", "left", "top", "right", "bottom", "seed_aspect", "square_iou", "expanded_iou", "best_raw_iou", "best_refined_iou"])
        writer.writerows(predictions)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("dataset/track_a_data"))
    parser.add_argument("--cache-dir", type=Path, default=Path("artifacts/track_a_reranked_top50_nms50"))
    parser.add_argument("--refiner-dir", type=Path, default=Path("artifacts/track_a_refined"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/track_a_rectangles"))
    parser.add_argument("--workers", type=int, default=6)
    references = parser.add_mutually_exclusive_group()
    references.add_argument("--weighted-reference", type=Path, help="Use weighted sampling and keep this run's refiner fixed.")
    references.add_argument("--ordinal-reference", type=Path, help="Keep a weighted run's refiner and 0.50 classifier fixed.")
    references.add_argument("--colour-reference", type=Path, help="Add colour cues to a weighted run with its refiner fixed.")
    references.add_argument("--hard-negative-reference", type=Path, help="Upweight held-out ranking mistakes from a colour-cue run.")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("The number of workers must be positive.")
    weighted_reference = (
        args.hard_negative_reference or args.colour_reference or args.ordinal_reference or args.weighted_reference
    )
    weighted = weighted_reference is not None
    if weighted and weighted_reference.resolve() == args.output_dir.resolve():
        parser.error("The weighted run needs a separate output directory from its reference.")
    fixed_models = joblib.load(weighted_reference / "model.joblib") if weighted else None
    original = None
    if args.hard_negative_reference or args.colour_reference or args.ordinal_reference:
        original = json.loads((weighted_reference / "metrics.json").read_text(encoding="utf-8"))
    colour = None
    if args.hard_negative_reference:
        colour = ContourSettings(**original["colour_settings"])
    elif args.colour_reference:
        selected = json.loads(Path("artifacts/track_a_contour_stages/metrics.json").read_text(encoding="utf-8"))
        colour = ContourSettings(**selected["selected_settings"])

    reference = json.loads((args.cache_dir / "metrics.json").read_text(encoding="utf-8"))
    seed = reference["seed"]
    train, test = split_by_person(list(read_annotations(args.data_dir / "train.csv")), test_size=0.2, seed=seed)
    training = Random(seed).sample(train, reference["train_photos"])
    test_sample = Random(seed).sample(test, reference["local_test_photos"])
    if {row.user_id for row in training} & {row.user_id for row in test_sample}:
        raise ValueError("A training person appears in the local test sample.")
    folds = person_fold_assignments(training, seed)
    if np.bincount(folds).tolist() != reference["fold_scoring_photos"]:
        raise ValueError("The person-grouped folds must match the cached run.")

    with np.load(args.cache_dir / "training_candidates.npz") as cache:
        square_features, square_ious = cache["features"], cache["ious"]
    anchors, truth, counts = cached_box_geometry(square_features, square_ious, training, reference["shortlist_limit"])
    ends = np.cumsum(counts)
    starts = np.r_[0, ends[:-1]]
    square_best = np.maximum.reduceat(square_ious, starts)
    photos = args.data_dir / "photos/train"

    print(f"Extracting rectangle HOG features around the cached boxes on {len(training):,} photos.", flush=True)
    rect_features, rect_ious, rect_actual, rect_weights = [], [], [], []
    square_colour = []
    rect_best = np.empty(len(training))
    with parallel_config(backend="loky", inner_max_num_threads=1):
        with Parallel(n_jobs=args.workers, return_as="generator") as parallel:
            prepared = parallel(
                delayed(training_rectangles)(photos, row, square_features[start:end], anchors[start:end], seed + index, weighted, colour)
                for index, (row, start, end) in enumerate(zip(training, starts, ends, strict=True))
            )
            for index, (features, ious, best, weights, square_cues) in enumerate(prepared):
                rect_features.append(features)
                rect_ious.append(ious)
                if weighted:
                    rect_weights.append(weights)
                else:
                    rect_actual.append(np.repeat(truth[starts[index]:starts[index]+1], len(ious), axis=0))
                if square_cues is not None:
                    square_colour.append(square_cues)
                rect_best[index] = best
                if (index + 1) % 1000 == 0:
                    print(f"  Processed {index + 1:,}/{len(training):,} photos.", flush=True)

    validation = summarize_fold_coverage(folds, square_best, rect_best)

    rectangles = np.concatenate(rect_features)
    rectangle_ious = np.concatenate(rect_ious)
    actual = None if weighted else np.concatenate((truth, np.concatenate(rect_actual)))
    square = np.column_stack((square_features, np.ones(len(square_features), dtype=np.float32)))
    if colour is not None:
        square = np.column_stack((square, np.concatenate(square_colour)))
    features = np.concatenate((square, rectangles))
    targets = np.concatenate((square_ious, rectangle_ious))
    if args.hard_negative_reference:
        photo_indices = np.arange(len(training))
        owners = np.concatenate((
            np.repeat(photo_indices, counts),
            np.repeat(photo_indices, [part.size for part in rect_ious]),
        ))
    del square_features, square, rectangles, rect_features, rect_ious, rect_actual, truth, anchors
    print(f"Fitting the ranking classifier on {len(targets):,} square and rectangular candidates.", flush=True)
    ranker = HistGradientBoostingClassifier(max_iter=120, min_samples_leaf=40, early_stopping=False, random_state=seed)
    if weighted:
        weights = np.concatenate(rect_weights)
        sample_weights = np.concatenate((np.ones(len(square_ious)), weights))
        refiners = fixed_models["refiners"]
        if args.hard_negative_reference:
            print("Mining top-ranked wrong boxes on held-out people.", flush=True)
            ranker = clone(fixed_models["ranker"])
            sample_weights, mined_folds = mine_hard_negatives(
                ranker, features, targets >= 0.5, sample_weights, owners, folds,
            )
            print("Fitting the final classifier with the upweighted negatives.", flush=True)
        if args.ordinal_reference:
            params = fixed_models["ranker"].get_params()
            classifiers = []
            for threshold in IOU_THRESHOLDS:
                if threshold == 0.5:
                    classifier = fixed_models["ranker"]
                else:
                    print(f"  Fitting IoU ≥ {threshold:.2f}.", flush=True)
                    classifier = HistGradientBoostingClassifier(**params).fit(
                        features, targets >= threshold, sample_weight=sample_weights,
                    )
                classifiers.append(classifier)
            ranker = ExpectedIoURanker(IOU_THRESHOLDS, tuple(classifiers))
        else:
            ranker.fit(features, targets >= 0.5, sample_weight=sample_weights)
    else:
        ranker.fit(features, targets >= 0.5)
        match = targets >= TRAIN_MIN_IOU
        print(f"Fitting box corrections on {match.sum():,} overlapping candidates.", flush=True)
        refiners = fit_refiners(features[match], correction_targets(features[match, -5:-1], actual[match]), seed)
    del features, actual

    predictions = evaluate_models(photos, test_sample, reference, args.cache_dir, args.refiner_dir, ranker, refiners, colour)
    report = {
        "aspect_ratios": ASPECT_RATIOS,
        "training_photos": len(training),
        "training_candidates": len(targets),
        "rectangular_training_candidates": int(rectangle_ious.size),
        "fold_coverage": validation,
    }
    if weighted:
        previous = load_predictions(weighted_reference / "local_predictions.csv")
        for row, old in zip(predictions, previous, strict=True):
            if row[0] != old["image_id"] or not np.allclose(
                row[-2:], [float(old["best_raw_iou"]), float(old["best_refined_iou"])], atol=1e-12, rtol=1e-10,
            ):
                raise ValueError("The weighted run must keep the reference candidate boxes and refiner fixed.")
        report["fixed_refiner"] = str(weighted_reference / "model.joblib")
        report["weighted_rectangle_positive_fraction"] = float(np.average(rectangle_ious >= 0.5, weights=weights))
    if original is not None:
        for field in ("training_candidates", "rectangular_training_candidates", "fold_coverage", "weighted_rectangle_positive_fraction"):
            if report[field] != original[field]:
                raise ValueError(f"The run must reuse the weighted training set. Mismatch: {field}.")
    if args.ordinal_reference:
        report["iou_thresholds"] = IOU_THRESHOLDS
    if args.hard_negative_reference:
        report["hard_negative_weight_multiplier"] = HARD_NEGATIVE_WEIGHT
        report["hard_negative_folds"] = mined_folds
    if colour is not None:
        report["colour_settings"] = asdict(colour)
        report["colour_features"] = ["mask_fill", "surrounding_mask_fill", "best_contour_iou"]
    write_results(args.output_dir, ranker, refiners, predictions, report)


if __name__ == "__main__":
    main()
