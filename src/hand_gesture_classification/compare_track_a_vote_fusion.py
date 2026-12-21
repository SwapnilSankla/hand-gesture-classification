"""Refine the geometric vote's selected box using its agreeing proposals."""

import argparse
import csv
import fcntl
import json
from pathlib import Path
from random import Random

import numpy as np

from .compare_track_a_detector_context import TRAIN_PHOTOS
from .compare_track_a_edge_refinement import digest, truth_corners
from .compare_track_a_final_crop_blend import TUNING_PHOTOS
from .compare_track_a_rerankers import mean_gain_interval
from .data import read_annotations, split_by_person
from .refine_track_a_boxes import ious_for_boxes
from .rerank_track_a_rectangles import load_predictions
from .track_a_selection_trials import distinct_seed_voters, photo_support, read_cached_photos
from .train_track_a_full import SEED, SHARD_PHOTOS, save_json, saved_test_rows


SETTINGS = ((0.0, 0.0),) + tuple(
    (overlap, fraction)
    for fraction in (0.25, 0.5, 0.75, 1.0)
    for overlap in (0.4, 0.55, 0.7, 0.85)
)


def vote_scores(candidates, fixed_weight, vote_weight):
    boxes = candidates[:, :4]
    seeds, classifier, crop = candidates[:, 5:8].T
    base = classifier + fixed_weight * crop
    order = np.argsort(-base, kind="stable")
    return base + vote_weight * photo_support(boxes, seeds, order), distinct_seed_voters(seeds, order)


def fuse_candidate(boxes, seeds, voters, winner, settings, *, reference_boxes=None):
    original = boxes[winner]
    fused = np.repeat(original[None, :], len(settings), axis=0)
    if len(boxes) == 1:
        return fused

    neighbors = voters[seeds[voters] != seeds[winner]]
    reference = boxes if reference_boxes is None else reference_boxes
    overlaps = ious_for_boxes(reference[neighbors], reference[winner])
    for index, (minimum_iou, fraction) in enumerate(settings):
        eligible = overlaps >= minimum_iou
        if fraction > 0 and eligible.any():
            average = np.average(boxes[neighbors[eligible]], axis=0, weights=overlaps[eligible])
            fused[index] = original + fraction * (average - original)
    return fused


def fused_boxes(candidates, fixed_weight, vote_weight, settings):
    scores, voters = vote_scores(candidates, fixed_weight, vote_weight)
    winner = int(scores.argmax())
    return winner, fuse_candidate(candidates[:, :4], candidates[:, 5], voters, winner, settings)


def evaluate(cache, rows, fixed_weight, vote_weight, settings):
    files = [cache / f"{start:06d}.npz" for start in range(0, len(rows), SHARD_PHOTOS)]
    photos = read_cached_photos(files)
    choices, scores, baseline = [], [], []
    for candidates, row in zip(photos, rows, strict=True):
        winner, boxes = fused_boxes(candidates, fixed_weight, vote_weight, settings)
        choices.append(boxes)
        scores.append(ious_for_boxes(boxes, truth_corners(np.asarray(row.box))))
        baseline.append(candidates[winner, -1])
    scores = np.asarray(scores)
    np.testing.assert_allclose(scores[:, 0], baseline, atol=1e-12, rtol=1e-10)
    return scores, np.asarray(choices)


def paired_threshold(baseline, selected, minimum, *, label="fusion"):
    before = baseline >= minimum
    after = selected >= minimum
    return {
        "baseline_count": int(before.sum()),
        f"{label}_count": int(after.sum()),
        "baseline_share": float(before.mean()),
        f"{label}_share": float(after.mean()),
        "misses_recovered": int((~before & after).sum()),
        "hits_lost": int((before & ~after).sum()),
    }


def fusion_inputs(data_dir, root):
    cache = root / "selection_trials"
    config = json.loads((root / "run.json").read_text())
    cache_config = json.loads((cache / "run.json").read_text())
    reference = config["frozen_context_run"]["pilot"]["reference"]
    annotation = data_dir / "train.csv"
    if (
        cache_config["schema"] != 1
        or digest(annotation) != reference["data"]["annotations_sha256"]
        or any(digest(root / name) != sha for name, sha in cache_config["source_sha256"].items())
    ):
        raise ValueError("The cached proposals use different annotations or models.")
    train, test = split_by_person(list(read_annotations(annotation)), test_size=0.2, seed=SEED)
    original_people = {row.user_id for row in Random(SEED).sample(train, TRAIN_PHOTOS)}
    tuning = Random(SEED).sample([row for row in train if row.user_id not in original_people], TUNING_PHOTOS)
    return cache, tuning, test


def run(data_dir, root):
    cache, tuning, test = fusion_inputs(data_dir, root)
    prior_metrics = json.loads((cache / "metrics.json").read_text())
    fixed_weight = prior_metrics["fixed_weight"]
    vote_weight = prior_metrics["chosen_settings"]["geometric_consensus"]
    tuning_scores, _ = evaluate(cache / "tuning", tuning, fixed_weight, vote_weight, SETTINGS)
    means = tuning_scores.mean(axis=0)
    np.testing.assert_allclose(means[0], prior_metrics["chosen_tuning_mean_iou"]["geometric_consensus"],
                               atol=1e-12, rtol=1e-10)
    selected = SETTINGS[int(means.argmax())]
    tuning_metrics = {
        "tuning_photos": len(tuning),
        "fixed_blend_weight": fixed_weight,
        "geometric_vote_weight": vote_weight,
        "minimum_neighbor_iou": selected[0],
        "movement_fraction": selected[1],
        "tuning_mean_iou": [
            {"minimum_neighbor_iou": overlap, "movement_fraction": fraction, "mean_iou": float(mean)}
            for (overlap, fraction), mean in zip(SETTINGS, means, strict=True)
        ],
    }
    output = root / "vote_fusion"
    save_json(output / "tuning_metrics.json", tuning_metrics)
    print(f"Tuning selected minimum overlap {selected[0]:g} and movement {selected[1]:g}; "
          f"mean IoU {means.max():.4f} vs {means[0]:.4f}.", flush=True)

    saved = saved_test_rows(test, root / "predictions.csv")
    previous = load_predictions(cache / "predictions.csv")
    identity = [(row["image_id"], row["user_id"]) for row in saved]
    if identity != [(row["image_id"], row["user_id"]) for row in previous]:
        raise ValueError("The geometric vote uses a different test manifest.")
    by_id = {row.image_id: row for row in test}
    rows = [by_id[image_id] for image_id, _ in identity]
    scores, boxes = evaluate(cache / "test", rows, fixed_weight, vote_weight, (SETTINGS[0], selected))
    baseline, fusion = scores.T
    np.testing.assert_allclose(baseline, [float(row["geometric_consensus"]) for row in previous],
                               atol=1e-12, rtol=1e-10)
    metrics = tuning_metrics | {
        "test_photos": len(rows),
        "boxes_moved": int(np.any(boxes[:, 0] != boxes[:, 1], axis=1).sum()),
        "baseline_mean_iou": float(baseline.mean()),
        "fusion_mean_iou": float(fusion.mean()),
        "mean_iou_gain_ci_95_by_user": mean_gain_interval(fusion - baseline, [user for _, user in identity], SEED),
        "iou_at_least_0_5": paired_threshold(baseline, fusion, 0.5),
        "iou_at_least_0_75": paired_threshold(baseline, fusion, 0.75),
    }
    temporary = output / "predictions.csv.tmp"
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow((
            "image_id", "user_id", "geometric_vote_iou", "fusion_iou",
            "original_left", "original_top", "original_right", "original_bottom",
            "fused_left", "fused_top", "fused_right", "fused_bottom",
        ))
        writer.writerows(
            (*pair, *ious, *coordinates.ravel())
            for pair, ious, coordinates in zip(identity, scores, boxes, strict=True)
        )
    temporary.replace(output / "predictions.csv")
    save_json(output / "metrics.json", metrics)
    print(json.dumps({key: value for key, value in metrics.items() if key != "tuning_mean_iou"}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("dataset/track_a_data"))
    parser.add_argument("--reranker-dir", type=Path, default=Path("artifacts/track_a_boosted_rerank_full_30000"))
    args = parser.parse_args()
    output = args.reranker_dir / "vote_fusion"
    output.mkdir(exist_ok=True)
    with (output / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args.data_dir, args.reranker_dir)


if __name__ == "__main__":
    main()
