"""Add contextual detector windows for the photos outside the 10,000-photo pilot."""

import numpy as np
from PIL import Image

from .compare_track_a_detector_context import (
    HOG_WIDTH, TRAIN_PHOTOS, ContextMap, initial_photo, scanner_context_levels, window_margins,
)
from .detection import STRIDE, WINDOW_SIZE, box_iou
from .refine_track_a_boxes import ious_for_boxes
from .train_track_a import annotated_box, image_path


def background_levels(photo, context, models, truth):
    """Keep flat grid locations and scores, building HOG rows only for chosen boxes."""
    geometries, margins, levels = [], [], []
    for hog, local, scale_x, scale_y in scanner_context_levels(photo, context):
        y, x = (np.indices(hog.shape[:2]).reshape(2, -1) * STRIDE)
        boxes = np.column_stack((x * scale_x, y * scale_y, (x + WINDOW_SIZE) * scale_x, (y + WINDOW_SIZE) * scale_y))
        eligible = ious_for_boxes(boxes, np.asarray(truth)) < 0.1
        geometries.append(boxes[eligible])
        margins.append(np.vstack([window_margins(hog, local, model).ravel()[eligible] for model in models]))
        levels.append((hog.reshape(-1, HOG_WIDTH), np.flatnonzero(eligible)))
    if not levels:
        return np.empty((0, 4)), np.empty((len(models), 0)), levels
    return np.concatenate(geometries), np.concatenate(margins, axis=1), levels


def top_distinct(boxes, scores, limit=3):
    """Match the previous hard-negative NMS without allocating every window object."""
    eligible = np.flatnonzero(scores > 0)
    ordered = eligible[np.argsort(-scores[eligible], kind="stable")]
    selected = []
    for index in ordered:
        if all(box_iou(boxes[index], boxes[other]) <= 0.3 for other in selected):
            selected.append(index)
            if len(selected) == limit:
                break
    return selected


def extra_negative_batches(photo, context, preliminary, model_ids, truth):
    models = tuple(model for index in model_ids for model in preliminary[index])
    boxes, scores, levels = background_levels(photo, context, models, truth)
    boundaries = np.r_[0, np.cumsum([len(indices) for _, indices in levels])]
    for position, model_id in enumerate(model_ids):
        first, second = scores[2 * position:2 * position + 2]
        kept = np.asarray(list(dict.fromkeys(top_distinct(boxes, first) + top_distinct(boxes, second))), dtype=np.intp)
        if not len(kept):
            continue
        parents = np.searchsorted(boundaries[1:], kept, side="right")
        hog = np.stack([levels[parent][0][levels[parent][1][row - boundaries[parent]]] for row, parent in zip(kept, parents, strict=True)])
        yield model_id, np.column_stack((hog, context.features(boxes[kept])))


def expanded_window_shard(photos, folds, preliminary, start, rows):
    features, labels, owners, miners = [], [], [], []
    for index, row in enumerate(rows, start=start + TRAIN_PHOTOS):
        with Image.open(image_path(photos, row)) as photo:
            context = ContextMap(photo)
            initial, labels_for_photo = initial_photo(photo, row, index, context)
            features.append(initial)
            labels.extend(labels_for_photo)
            owners.extend([index] * len(initial))
            miners.extend([-1] * len(initial))
            eligible = [model for model in range(4) if model != folds[index] + 1]
            negatives = extra_negative_batches(photo, context, preliminary, eligible, annotated_box(row, photo.size))
            for model_id, batch in negatives:
                features.append(batch)
                labels.extend([0] * len(batch))
                owners.extend([index] * len(batch))
                miners.extend([model_id] * len(batch))
    return {
        "features": np.concatenate(features), "labels": np.asarray(labels, dtype=np.int8),
        "owners": np.asarray(owners, dtype=np.int32), "models": np.asarray(miners, dtype=np.int8),
    }
