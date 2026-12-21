"""Cache bounded training proposals for the full combined Track A reranker."""

import numpy as np
from PIL import Image

from .compare_track_a_combined_proposals import (
    HOG_GROUP_SIZE, RANK_COLUMN, RATIO_COLUMN, hog_proposals, hog_slot, merged_features,
)
from .compare_track_a_direct_rectangles import direct_shortlist, rectangle_vectors, refined_crops
from .compare_track_a_edge_refinement import truth_corners
from .full_track_a_candidates import RANK_FEATURES
from .refine_track_a_boxes import ious_for_boxes
from .train_track_a import image_path
from .train_track_a_full import SEED, SHARD_PHOTOS


PROPOSAL_BANDS = (0.25, 0.5, 0.65)
BAND_LIMITS = (6, 6, 8, 8)
HOG_PREFIX = 30_000


def band_sample(overlaps, rng):
    bands = np.searchsorted(PROPOSAL_BANDS, overlaps, side="right")
    selected, weights = [], []
    for band, limit in enumerate(BAND_LIMITS):
        eligible = np.flatnonzero(bands == band)
        count = min(len(eligible), limit)
        if count:
            picked = rng.choice(eligible, count, replace=False)
            selected.extend(picked)
            weights.extend([len(eligible) / count] * count)
    order = np.argsort(selected, kind="stable")
    return np.asarray(selected, dtype=np.intp)[order], np.asarray(weights, dtype=np.float64)[order]


def hog_cache(hog_pilot, hog_expanded, start):
    if start + SHARD_PHOTOS > HOG_PREFIX:
        return None
    cached = hog_pilot if start + SHARD_PHOTOS <= 10_000 else hog_expanded
    path = cached / f"{start:06d}.npz"
    with np.load(path) as bank:
        return {name: bank[name] for name in ("features", "final_crop", "ious", "targets", "weights", "owners", "square")}


def cached_hog_rows(cache, index, slots, rng):
    owners = cache["owners"]
    left, right = np.searchsorted(owners, (index, index + 1))
    original = cache["features"][left:right]
    keep = hog_slot(original[:, RANK_COLUMN], cache["square"][left:right], original[:, RATIO_COLUMN]) < slots
    rows = np.flatnonzero(keep) + left
    selected, factor = band_sample(cache["ious"][rows], rng)
    rows = rows[selected]
    return (cache["features"][rows], cache["final_crop"][rows], cache["ious"][rows], cache["targets"][rows],
            cache["weights"][rows] * factor)


def read_candidate_counts(files):
    photos = 0
    rows = 0
    for path in files:
        with np.load(path) as shard:
            owners = shard["owners"]
            photos += len(np.unique(owners))
            rows += len(owners)
    return photos, rows


def training_batch(photos, hog_pilot, hog_expanded, hog_detectors, direct_detectors, folds, settings, colour,
                   refiners, start, rows):
    cache = hog_cache(hog_pilot, hog_expanded, start)
    budget = HOG_GROUP_SIZE * settings["shortlist_limit"]
    feature, crop, ious, targets, weights, owners = [], [], [], [], [], []
    for index, row in enumerate(rows, start=start):
        rng = np.random.default_rng(SEED + index)
        fold = folds[index]
        truth = truth_corners(np.asarray(row.box))
        with Image.open(image_path(photos, row)) as photo:
            direct, margins = direct_shortlist(photo, direct_detectors[fold], settings)
            direct_ious = ious_for_boxes(direct, truth)
            direct_ids, direct_weights = band_sample(direct_ious, rng)
            direct_vectors = (
                rectangle_vectors(photo, direct, margins, direct_ids) if len(direct_ids)
                else np.empty((0, RANK_FEATURES - 3), dtype=np.float32)
            )
            if cache is None:
                hog, hog_vectors = hog_proposals(photo, hog_detectors[fold], settings, budget - len(direct))
                hog_ious = ious_for_boxes(hog, truth)
                hog_ids, hog_weights = band_sample(hog_ious, rng)
                boxes = np.concatenate((hog[hog_ids], direct[direct_ids]))
                vectors = np.concatenate((hog_vectors[hog_ids], direct_vectors))
                if not len(boxes):
                    continue
                raw, refined, appearance = refined_crops(photo, boxes, vectors, colour, refiners[fold])
                before = np.r_[hog_ious[hog_ids], direct_ious[direct_ids]]
                after = ious_for_boxes(refined, truth)
                combined_weights = np.r_[hog_weights, direct_weights]
                split = len(hog_ids)
            else:
                original, final, hog_before, hog_after, hog_weights = cached_hog_rows(
                    cache, index, budget - len(direct), rng,
                )
                if len(direct_ids):
                    direct_raw, refined, direct_crop = refined_crops(
                        photo, direct[direct_ids], direct_vectors, colour, refiners[fold],
                    )
                    after = np.r_[hog_after, ious_for_boxes(refined, truth)]
                else:
                    direct_raw, direct_crop, after = original[:0], final[:0], hog_after
                raw = np.concatenate((original, direct_raw))
                appearance = np.concatenate((final, direct_crop))
                before = np.r_[hog_before, direct_ious[direct_ids]]
                combined_weights = np.r_[hog_weights, direct_weights]
                split = len(original)
        feature.append(merged_features(raw[:split], raw[split:]))
        crop.append(merged_features(appearance[:split], appearance[split:]))
        ious.append(before)
        targets.append(after)
        weights.append(combined_weights)
        owners.append(np.full(len(raw), index, dtype=np.int32))
    count = sum(map(len, owners))
    return {
        "features": np.concatenate(feature) if count else np.empty((0, RANK_FEATURES + 1), dtype=np.float32),
        "final_crop": np.concatenate(crop) if count else np.empty((0, 897), dtype=np.float32),
        "ious": np.concatenate(ious) if count else np.empty(0),
        "targets": np.concatenate(targets) if count else np.empty(0),
        "weights": np.concatenate(weights) if count else np.empty(0),
        "owners": np.concatenate(owners) if count else np.empty(0, dtype=np.int32),
        "square": np.ones(count, dtype=bool),
    }
