"""Track A training orchestrator (detector -> 2-stage box refiner -> appearance verifier)."""

import argparse
import json
from pathlib import Path
from random import Random
from typing import Any

import numpy as np
from joblib import Parallel, delayed
from PIL import Image
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

from ..shared.data import read_annotations, split_by_person
from ..shared.runs import open_run
from .channel_map import ChannelMap
from .detector import fit_detector, scan_rectangles
from .geometry import NMS_IOU, TOP_K, image_path, ious_for_boxes, ranked_nms, truth_corners
from .predict_track_a import predict_hand
from .ranker import fit_ranker, ranking_features
from .refiner import MAX_EDGE_SHIFT, apply_refiner, box_features, fit_refiners
from .verifier import crop_appearance, fit_verifier

SEED = 42
MAX_REFINER_BOXES_PER_IMAGE = 10


def _collect_proposals_for_rows(images: Path, rows: list, booster) -> list[tuple[Any, np.ndarray, np.ndarray]]:
    """Generate out-of-fold proposals (row, boxes, margins) for refiner and verifier training."""
    proposals = []
    for row in rows:
        with Image.open(image_path(images, row)) as opened:
            image = opened.convert("RGB")
            channels = ChannelMap(image)
            boxes, margins = scan_rectangles(image, channels, booster)
            if not len(boxes):
                continue
            keep = ranked_nms(boxes, margins, NMS_IOU, TOP_K)
            proposals.append((row, boxes[keep], margins[keep]))
    return proposals


def _refiner_targets_for_batch(
    images: Path,
    batch: list[tuple[Any, np.ndarray, np.ndarray]],
    stage1_refiners=None,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Compute (features, edge_targets) for overlapping proposals, optionally after stage-1 refinement."""
    ref_x, ref_y = [], []
    for row, boxes, margins in batch:
        with Image.open(image_path(images, row)) as opened:
            channels = ChannelMap(opened.convert("RGB"))
        current = apply_refiner(boxes, channels, margins, stage1_refiners) if stage1_refiners is not None else boxes
        truth = truth_corners(np.asarray(row.box))
        ious = ious_for_boxes(current, truth)
        good_idx = np.flatnonzero(ious >= 0.25)
        if len(good_idx):
            if len(good_idx) > MAX_REFINER_BOXES_PER_IMAGE:
                top_order = np.argsort(-ious[good_idx], kind="stable")[:MAX_REFINER_BOXES_PER_IMAGE]
                good_idx = good_idx[top_order]
            b_good = current[good_idx]
            w = np.maximum(b_good[:, 2] - b_good[:, 0], 1e-6)
            h = np.maximum(b_good[:, 3] - b_good[:, 1], 1e-6)
            targets = np.clip(
                (truth - b_good) / np.column_stack((w, h, w, h)), -MAX_EDGE_SHIFT, MAX_EDGE_SHIFT
            )
            ref_x.append(box_features(channels, b_good, margins[good_idx]))
            ref_y.append(targets)
    return (np.vstack(ref_x), np.vstack(ref_y)) if ref_x else None


def _verifier_samples_for_batch(
    images: Path,
    batch: list[tuple[Any, np.ndarray, np.ndarray]],
    refiners,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Extract appearance features and target IoUs on refined proposals (fixing train/test mismatch)."""
    app_x, app_y = [], []
    for row, boxes, margins in batch:
        with Image.open(image_path(images, row)) as opened:
            image = opened.convert("RGB")
        channels = ChannelMap(image)
        refined = apply_refiner(boxes, channels, margins, refiners)
        truth = truth_corners(np.asarray(row.box))
        ious = ious_for_boxes(refined, truth)

        # Balanced selection: top-8 by detector margin + top-8 by IoU
        top_margin = np.argsort(-margins, kind="stable")[:8]
        top_iou = np.argsort(-ious, kind="stable")[:8]
        order = np.unique(np.concatenate((top_margin, top_iou)))
        app_x.append(crop_appearance(image, refined[order]))
        app_y.append(ious[order])
    return np.vstack(app_x), np.concatenate(app_y)


def _ranker_samples_for_batch(
    images: Path,
    batch: list[tuple[Any, np.ndarray, np.ndarray]],
    refiners,
    verifier,
) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """Build per-image (ranking_features, true_ious) groups on person-disjoint proposals."""
    samples = []
    for row, boxes, margins in batch:
        with Image.open(image_path(images, row)) as opened:
            rgb = opened.convert("RGB")
        channels = ChannelMap(rgb)
        refined = apply_refiner(boxes, channels, margins, refiners)
        verify = np.clip(verifier.predict(crop_appearance(rgb, refined)), 0.0, 1.0)
        truth = truth_corners(np.asarray(row.box))
        ious = ious_for_boxes(refined, truth).astype(np.float32)
        samples.append((ranking_features(boxes, refined, margins, verify), ious))
    return np.vstack([x for x, _ in samples]), np.concatenate([y for _, y in samples]), [len(y) for _, y in samples]


def _fit_candidate_ranker(
    run,
    images: Path,
    rank_proposals: list[tuple[Any, np.ndarray, np.ndarray]],
    refiners,
    verifier,
    workers: int,
):
    """Train a pairwise XGBRanker on person-disjoint out-of-fold proposals."""
    if not rank_proposals:
        return None
    shards = run.batches(
        "ranker-samples", _ranker_samples_for_batch, workers,
        ((images, rank_proposals[i:i + 256], refiners, verifier) for i in range(0, len(rank_proposals), 256)),
    )
    x_rank = np.vstack([x for x, _, _ in shards])
    y_rank = np.concatenate([y for _, y, _ in shards])
    groups = [size for _, _, sizes in shards for size in sizes]
    print(f"Training pairwise candidate ranker on {len(groups):,} images ({len(x_rank):,} boxes)...", flush=True)
    return fit_ranker(x_rank, y_rank, groups, workers, seed=SEED)


def _fit_edge_stage(run, stage, images, proposals, workers, previous=None):
    batches = run.batches(
        f"edge-{stage}-samples", _refiner_targets_for_batch, workers,
        ((images, proposals[i:i + 256], previous) for i in range(0, len(proposals), 256)),
    )
    batches = [batch for batch in batches if batch is not None]
    if not batches:
        raise ValueError(f"No proposals qualify for the stage-{stage} refiner.")
    features = np.vstack([x for x, _ in batches])
    targets = np.vstack([y for _, y in batches])
    print(f"Training stage-{stage} edge refiners on {len(features):,} boxes.", flush=True)
    return fit_refiners(features, targets, workers, seed=SEED if stage == 1 else SEED + 10)


def _fit_appearance(run, images, proposals, refiners, workers):
    batches = run.batches(
        "appearance-samples", _verifier_samples_for_batch, workers,
        ((images, proposals[i:i + 256], refiners) for i in range(0, len(proposals), 256)),
    )
    features = np.vstack([x for x, _ in batches])
    targets = np.concatenate([y for _, y in batches])
    print(f"Training appearance verifier on {len(features):,} refined crops.", flush=True)
    return fit_verifier(features, targets, workers, seed=SEED)


def _fold_mining_rows(mining_rows, held_out_rows):
    excluded_users = {row.user_id for row in held_out_rows}
    return [row for row in mining_rows if row.user_id not in excluded_users][:1000]


def _evaluate_photo(images, row, model):
    with Image.open(image_path(images, row)) as image:
        box = predict_hand(image, model)
    if box is None:
        return 0.0
    return float(ious_for_boxes(np.asarray([box]), truth_corners(np.asarray(row.box)))[0])


def _train_hand_prediction_pipeline(
    run,
    annotations_path: Path,
    images_path: Path,
    number_of_detector_images: int,
    number_of_mining_images: int,
    number_of_verifier_images: int,
    number_of_test_images: int,
    number_of_workers: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    annotations = list(read_annotations(annotations_path))
    train_pool, test_pool = split_by_person(annotations, test_size=0.2, seed=SEED)

    rng = Random(SEED)
    detector_rows = rng.sample(train_pool, min(number_of_detector_images, len(train_pool)))
    mining_rows = rng.sample(train_pool, min(number_of_mining_images, len(train_pool)))
    verifier_rows = rng.sample(train_pool, min(number_of_verifier_images, len(train_pool)))
    test_rows = rng.sample(test_pool, min(number_of_test_images, len(test_pool)))

    run.record_split("local", detector=detector_rows, mining=mining_rows, proposals=verifier_rows, test=test_rows)
    if len({row.user_id for row in verifier_rows}) < 3:
        raise ValueError("Track A needs at least three training people for out-of-fold proposals.")

    # 1. Fit 3 person-grouped fold detectors to generate leak-free proposals
    folds = GroupKFold(n_splits=3)
    ver_users = [r.user_id for r in verifier_rows]
    proposals: list[tuple[Any, np.ndarray, np.ndarray]] = []
    for fold_idx, (tr_idx, va_idx) in enumerate(folds.split(verifier_rows, groups=ver_users)):
        print(f"Training fold {fold_idx + 1}/3 detector for out-of-fold proposals...", flush=True)
        name = f"fold-{fold_idx + 1}"
        train_rows = [verifier_rows[i] for i in tr_idx]
        held_out_rows = [verifier_rows[i] for i in va_idx]
        fold_mining = _fold_mining_rows(mining_rows, held_out_rows)
        run.record_split(name, detector=train_rows, mining=fold_mining, proposals=held_out_rows)
        fold_det = run.checkpoint(
            f"{name}/detector", fit_detector, run, name, images_path, train_rows, fold_mining,
            number_of_workers, seed=SEED,
        )
        shards = run.batches(
            f"{name}/proposals", _collect_proposals_for_rows, number_of_workers,
            ((images_path, held_out_rows[i:i + 256], fold_det) for i in range(0, len(held_out_rows), 256)),
            mmap_mode=None,
        )
        for shard in shards:
            proposals.extend(shard)
    if not proposals:
        raise ValueError("No out-of-fold hand proposals. Check the input images and training sample.")

    # 2. Fit the detector used at inference.
    print("Preparing the final detector.", flush=True)
    final_detector = run.checkpoint(
        "final-detector/model", fit_detector, run, "final-detector", images_path, detector_rows, mining_rows,
        number_of_workers, seed=SEED,
    )

    # 3. Fit two refiners on successive versions of each proposal.
    stage1 = run.checkpoint("edge-1", _fit_edge_stage, run, 1, images_path, proposals, number_of_workers)
    stage2 = run.checkpoint("edge-2", _fit_edge_stage, run, 2, images_path, proposals, number_of_workers, stage1)
    refiners = stage1, stage2

    # 4. Split proposals by person: 75% for verifier, 25% leak-free for candidate ranker
    prop_users = [row.user_id for row, _, _ in proposals]
    if len(set(prop_users)) >= 4:
        ver_idx, rank_idx = next(
            GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=SEED).split(proposals, groups=prop_users)
        )
        ver_proposals = [proposals[i] for i in ver_idx]
        rank_proposals = [proposals[i] for i in rank_idx]
    else:
        ver_proposals, rank_proposals = proposals, []

    run.record_split("proposal_fit", verifier=[row for row, _, _ in ver_proposals],
                     ranker=[row for row, _, _ in rank_proposals])
    verifier = run.checkpoint("verifier", _fit_appearance, run, images_path, ver_proposals, refiners, number_of_workers)
    ranker = run.checkpoint(
        "ranker", _fit_candidate_ranker, run, images_path, rank_proposals, refiners, verifier, number_of_workers,
    )

    model: dict[str, Any] = {
        "detector": final_detector,
        "refiners": refiners,
        "verifier": verifier,
        "ranker": ranker,
        "verifier_weight": 4.0,
    }

    # 5. Evaluate on the person-disjoint test split.
    def evaluate():
        with Parallel(n_jobs=number_of_workers) as pool:
            return np.asarray(pool(delayed(_evaluate_photo)(images_path, row, model) for row in test_rows))

    ious = run.checkpoint("test-ious", evaluate)
    metrics = {
        "test_images": len(test_rows),
        "mean_iou": float(ious.mean()),
        "share_at_0_5": float((ious >= 0.5).mean()),
        "share_at_0_75": float((ious >= 0.75).mean()),
    }
    return model, metrics


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("dataset/track_a_data"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/track_a"))
    parser.add_argument("--number-of-detector-images", type=int, default=20000)
    parser.add_argument("--number-of-mining-images", type=int, default=3000)
    parser.add_argument("--number-of-verifier-images", type=int, default=20000)
    parser.add_argument("--number-of-test-images", type=int, default=2000)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args(argv)
    settings = {key: value for key, value in vars(args).items() if key not in {"data_dir", "output_dir"}}
    if any(value < 1 for value in settings.values()):
        parser.error("All photo counts and the worker count must be positive.")
    annotations = args.data_dir / "train.csv"
    try:
        with open_run(args.output_dir, "a", annotations, {"seed": SEED, "test_size": 0.2, **settings}) as run:
            if run.complete:
                metrics = run.metrics()
            else:
                settings["number_of_workers"] = settings.pop("workers")
                model, metrics = _train_hand_prediction_pipeline(run, annotations, args.data_dir / "photos/train", **settings)
                run.finish(model, metrics)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
