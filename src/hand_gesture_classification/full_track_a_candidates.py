"""Prepare and fit the full-data Track A box models from bounded feature shards."""

from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

from .color_contours import ContourSettings, candidate_colour_cues
from .data import HandAnnotation
from .refine_track_a_boxes import TRAIN_MIN_IOU, anchor_corners, correction_targets, ious_for_boxes
from .rerank_track_a import ranking_features, shortlist
from .rerank_track_a_rectangles import (
    HARD_NEGATIVE_WEIGHT,
    hard_negative_indices,
    rectangle_features,
    rectangle_training_indices,
    rectangular_proposals,
    weighted_rectangle_samples,
)
from .train_track_a import annotated_box, image_path
from .detection import box_iou


RANK_FEATURES = 452
REFINER_FEATURES = 449
BIN_ROWS = 32_768


class ChunkedHistogramBinning:
    """Apply sklearn's fitted histogram bins in row chunks before regular tree fitting."""

    def _bin_data(self, X, sample_weight, is_training_data):
        if not is_training_data:
            return super()._bin_data(X, sample_weight, is_training_data)
        self._bin_mapper.fit(X, sample_weight=sample_weight)
        binned = np.empty(X.shape, dtype=np.uint8, order="F")
        for start in range(0, len(X), BIN_ROWS):
            chunk = slice(start, start + BIN_ROWS)
            binned[chunk] = self._bin_mapper.transform(X[chunk])
        return binned


class DiskBackedRanker(ChunkedHistogramBinning, HistGradientBoostingClassifier):
    pass


class DiskBackedRegressor(ChunkedHistogramBinning, HistGradientBoostingRegressor):
    pass


def candidate_features(
    photos: Path, detectors: tuple, folds: np.ndarray, settings: dict, colour: ContourSettings,
    seed: int, start: int, rows: list[HandAnnotation],
) -> dict:
    rank_features, ious, weights, owners, square_counts = [], [], [], [], []
    refiner_features, targets, refiner_square_counts = [], [], []
    for index, row in enumerate(rows, start=start):
        with Image.open(image_path(photos, row)) as photo:
            detector = detectors[folds[index] + 1]
            windows = shortlist(photo, detector, settings["shortlist_limit"], settings["nms_iou"])
            if not windows:
                continue
            square = ranking_features(windows, photo.size, settings["hog_grid"])
            anchors = square[:, -4:].astype(np.float64)
            square_ious = np.asarray([box_iou(window.box, annotated_box(row, photo.size)) for window in windows])
            rects, origins, ratios = rectangular_proposals(anchors)
            x, y, w, h = row.box
            rect_ious = ious_for_boxes(rects, np.asarray((x, y, x + w, y + h)))
            ranked, rect_weights = weighted_rectangle_samples(rect_ious, seed + index)
            refined = rectangle_training_indices(rect_ious, seed + index)
            refined = refined[rect_ious[refined] >= TRAIN_MIN_IOU]
            used = np.union1d(ranked, refined)
            rect_features = rectangle_features(photo.convert("L"), rects[used], square[origins[used]], ratios[used])
            square_features = np.column_stack((square, np.ones(len(square), dtype=np.float32)))
            rank_rect = rect_features[np.searchsorted(used, ranked)]
            boxes = np.concatenate((anchor_corners(anchors), rects[ranked]))
            cues = candidate_colour_cues(photo, boxes, colour)
        features = np.column_stack((np.concatenate((square_features, rank_rect)), cues))
        rank_features.append(features)
        ious.append(np.concatenate((square_ious, rect_ious[ranked])))
        weights.append(np.r_[np.ones(len(square)), rect_weights])
        owners.append(np.full(len(features), index, dtype=np.int32))
        square_counts.append(len(square))

        square_match = square_ious >= TRAIN_MIN_IOU
        matches = np.concatenate((square_features[square_match], rect_features[np.searchsorted(used, refined)]))
        refiner_features.append(matches)
        targets.append(correction_targets(matches[:, -5:-1], np.broadcast_to(row.box, (len(matches), 4))))
        refiner_square_counts.append(int(square_match.sum()))
    rank = np.concatenate(rank_features) if rank_features else np.empty((0, RANK_FEATURES), dtype=np.float32)
    refiner = np.concatenate(refiner_features) if refiner_features else np.empty((0, REFINER_FEATURES), dtype=np.float32)
    targets = np.concatenate(targets) if targets else np.empty((0, 4))
    square = square_mask(square_counts, [len(part) for part in rank_features])
    refiner_square = square_mask(refiner_square_counts, [len(part) for part in refiner_features])
    return {
        "features": rank,
        "ious": np.concatenate(ious) if ious else np.empty(0),
        "weights": np.concatenate(weights) if weights else np.empty(0),
        "owners": np.concatenate(owners) if owners else np.empty(0, dtype=np.int32),
        "square": square,
        "refiner_features": refiner,
        "refiner_targets": targets,
        "refiner_square": refiner_square,
    }


def square_mask(counts: list[int], lengths: list[int]) -> np.ndarray:
    mask = np.zeros(sum(lengths), dtype=bool)
    start = 0
    for count, length in zip(counts, lengths, strict=True):
        mask[start:start + count] = True
        start += length
    return mask


def rank_data(
    files: list[Path], path: Path, folds: np.ndarray, excluded: int | None, mined: list[Path],
) -> tuple[np.memmap, np.ndarray, np.ndarray]:
    counts = np.zeros(2, dtype=np.int64)
    for file in files:
        with np.load(file) as shard:
            use = selected_rows(shard, folds, excluded)
            squares = int(shard["square"][use].sum())
            counts += (squares, len(use) - squares)
    total = int(counts.sum())
    with np.load(files[0]) as shard:
        width = shard["features"].shape[1]
    features = np.lib.format.open_memmap(path, mode="w+", dtype=np.float64, shape=(total, width))
    targets = np.empty(total, dtype=bool)
    weights = np.empty(total)
    starts = [0, int(counts[0])]
    for index, file in enumerate(files):
        with np.load(file) as shard:
            use = selected_rows(shard, folds, excluded)
            square = shard["square"]
            source_features = shard["features"]
            source_targets = shard["ious"] >= 0.5
            source_weights = shard["weights"]
            if mined:
                with np.load(mined[index]) as mistakes:
                    source_weights[mistakes["rows"]] *= HARD_NEGATIVE_WEIGHT
            for kind, selected in enumerate((square[use], ~square[use])):
                rows = use[selected]
                out = slice(starts[kind], starts[kind] + len(rows))
                features[out] = source_features[rows]
                targets[out] = source_targets[rows]
                weights[out] = source_weights[rows]
                starts[kind] += len(rows)
    features.flush()
    return features, targets, weights


def selected_rows(shard: np.lib.npyio.NpzFile, folds: np.ndarray, excluded: int | None) -> np.ndarray:
    owners = shard["owners"]
    if excluded is None:
        return np.arange(len(owners))
    return np.flatnonzero(folds[owners] != excluded)


def refiner_data(files: list[Path], path: Path) -> tuple[np.memmap, np.ndarray]:
    counts = np.zeros(2, dtype=np.int64)
    for file in files:
        with np.load(file) as shard:
            squares = shard["refiner_square"]
            counts += (squares.sum(), (~squares).sum())
    total = int(counts.sum())
    features = np.lib.format.open_memmap(path, mode="w+", dtype=np.float64, shape=(total, REFINER_FEATURES))
    targets = np.empty((total, 4))
    starts = [0, int(counts[0])]
    for file in files:
        with np.load(file) as shard:
            squares = shard["refiner_square"]
            source = shard["refiner_features"]
            corrections = shard["refiner_targets"]
            for kind, subset in enumerate((squares, ~squares)):
                count = np.count_nonzero(subset)
                out = slice(starts[kind], starts[kind] + count)
                features[out] = source[subset]
                targets[out] = corrections[subset]
                starts[kind] += count
    features.flush()
    return features, targets


def mine_ranker_shard(file: Path, folds: np.ndarray, rankers: tuple) -> np.ndarray:
    with np.load(file) as shard:
        owners = shard["owners"]
        features = shard["features"]
        positive = shard["ious"] >= 0.5
    mistakes = []
    for fold, ranker in enumerate(rankers):
        rows = np.flatnonzero(folds[owners] == fold)
        if rows.size:
            scores = ranker.predict_proba(features[rows])[:, 1]
            mistakes.append(rows[hard_negative_indices(owners[rows], scores, positive[rows])])
    return np.concatenate(mistakes) if mistakes else np.empty(0, dtype=np.intp)
