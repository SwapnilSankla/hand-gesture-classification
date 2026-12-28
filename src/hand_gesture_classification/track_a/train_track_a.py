"""Track A training orchestrator (detector -> 2-stage box refiner -> appearance verifier)."""

import argparse
import json
from pathlib import Path
from random import Random
from typing import Any

import joblib
import numpy as np
from joblib import Parallel, delayed
from PIL import Image
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

from ..shared.data import read_annotations, split_by_person
from .channel_map import ChannelMap
from .detector import fit_detector, scan_rectangles
from .geometry import NMS_IOU, TOP_K, image_path, ious_for_boxes, ranked_nms, truth_corners
from .predict_track_a import predict_hand
from .ranker import fit_ranker, ranking_features
from .refiner import MAX_EDGE_SHIFT, apply_refiner, box_features, fit_refiners
from .verifier import crop_appearance, fit_verifier

SEED = 42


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
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Compute (features, edge_targets) for overlapping proposals, optionally after stage-1 refinement."""
    ref_x, ref_y = [], []
    for row, boxes, margins in batch:
        with Image.open(image_path(images, row)) as opened:
            channels = ChannelMap(opened.convert("RGB"))
        current = apply_refiner(boxes, channels, margins, stage1_refiners) if stage1_refiners is not None else boxes
        truth = truth_corners(np.asarray(row.box))
        ious = ious_for_boxes(current, truth)
        good = ious >= 0.25
        if good.any():
            b_good = current[good]
            w = np.maximum(b_good[:, 2] - b_good[:, 0], 1e-6)
            h = np.maximum(b_good[:, 3] - b_good[:, 1], 1e-6)
            targets = np.clip(
                (truth - b_good) / np.column_stack((w, h, w, h)), -MAX_EDGE_SHIFT, MAX_EDGE_SHIFT
            )
            ref_x.append(box_features(channels, b_good, margins[good]))
            ref_y.append(targets)
    return ref_x, ref_y


def _verifier_samples_for_batch(
    images: Path,
    batch: list[tuple[Any, np.ndarray, np.ndarray]],
    refiners,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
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
    return app_x, app_y


def _ranker_samples_for_batch(
    images: Path,
    batch: list[tuple[Any, np.ndarray, np.ndarray]],
    refiners,
    verifier,
) -> list[tuple[np.ndarray, np.ndarray]]:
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
    return samples


def _fit_candidate_ranker(
    images: Path,
    rank_proposals: list[tuple[Any, np.ndarray, np.ndarray]],
    refiners,
    verifier,
    workers: int,
):
    """Train a pairwise XGBRanker on person-disjoint out-of-fold proposals."""
    if not rank_proposals:
        return None
    shards = Parallel(n_jobs=workers)(
        delayed(_ranker_samples_for_batch)(images, rank_proposals[i:i + 256], refiners, verifier)
        for i in range(0, len(rank_proposals), 256)
    )
    items = [item for shard in shards for item in shard]
    x_rank = np.vstack([x for x, _ in items])
    y_rank = np.concatenate([y for _, y in items])
    groups = [len(y) for _, y in items]
    print(f"Training pairwise candidate ranker on {len(items):,} images ({len(x_rank):,} boxes)...", flush=True)
    return fit_ranker(x_rank, y_rank, groups, workers, seed=SEED)


def _train_hand_prediction_pipeline(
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

    # 1. Fit 3 person-grouped fold detectors to generate leak-free proposals
    folds = GroupKFold(n_splits=3)
    ver_users = [r.user_id for r in verifier_rows]
    proposals: list[tuple[Any, np.ndarray, np.ndarray]] = []
    for fold_idx, (tr_idx, va_idx) in enumerate(folds.split(verifier_rows, groups=ver_users)):
        print(f"Training fold {fold_idx + 1}/3 detector for out-of-fold proposals...", flush=True)
        fold_det = fit_detector(
            images_path, [verifier_rows[i] for i in tr_idx], mining_rows[:1000], number_of_workers, seed=SEED
        )
        va_rows = [verifier_rows[i] for i in va_idx]
        shards = Parallel(n_jobs=number_of_workers)(
            delayed(_collect_proposals_for_rows)(images_path, va_rows[i:i + 256], fold_det)
            for i in range(0, len(va_rows), 256)
        )
        for shard in shards:
            proposals.extend(shard)

    # 2. Fit full detector
    print("Training final detector...", flush=True)
    final_detector = fit_detector(images_path, detector_rows, mining_rows, number_of_workers, seed=SEED)

    # 3. Fit 2-stage edge-offset refiners
    ref1_shards = Parallel(n_jobs=number_of_workers)(
        delayed(_refiner_targets_for_batch)(images_path, proposals[i:i + 256])
        for i in range(0, len(proposals), 256)
    )
    X_ref1 = np.vstack([x for rx, _ in ref1_shards for x in rx])
    Y_ref1 = np.vstack([y for _, ry in ref1_shards for y in ry])
    print(f"Training stage-1 edge refiners on {len(X_ref1):,} boxes...", flush=True)
    stage1_refiners = fit_refiners(X_ref1, Y_ref1, number_of_workers, seed=SEED)

    ref2_shards = Parallel(n_jobs=number_of_workers)(
        delayed(_refiner_targets_for_batch)(images_path, proposals[i:i + 256], stage1_refiners)
        for i in range(0, len(proposals), 256)
    )
    X_ref2 = np.vstack([x for rx, _ in ref2_shards for x in rx])
    Y_ref2 = np.vstack([y for _, ry in ref2_shards for y in ry])
    print(f"Training stage-2 edge refiners on {len(X_ref2):,} boxes...", flush=True)
    stage2_refiners = fit_refiners(X_ref2, Y_ref2, number_of_workers, seed=SEED + 10)
    refiners = (stage1_refiners, stage2_refiners)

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

    app_shards = Parallel(n_jobs=number_of_workers)(
        delayed(_verifier_samples_for_batch)(images_path, ver_proposals[i:i + 256], refiners)
        for i in range(0, len(ver_proposals), 256)
    )
    X_app = np.vstack([x for ax, _ in app_shards for x in ax])
    y_app = np.concatenate([y for _, ay in app_shards for y in ay])
    print(f"Training appearance verifier on {len(X_app):,} refined crops...", flush=True)
    verifier = fit_verifier(X_app, y_app, number_of_workers, seed=SEED)

    ranker = _fit_candidate_ranker(images_path, rank_proposals, refiners, verifier, number_of_workers)

    model: dict[str, Any] = {
        "detector": final_detector,
        "refiners": refiners,
        "verifier": verifier,
        "ranker": ranker,
        "verifier_weight": 4.0,
    }

    # 5. Evaluate on person-disjoint test split
    def eval_one(row):
        with Image.open(image_path(images_path, row)) as image:
            pred = predict_hand(image, model)
        if pred is None:
            return 0.0
        return float(ious_for_boxes(pred[None, :], truth_corners(np.asarray(row.box)))[0])

    ious = np.array(Parallel(n_jobs=number_of_workers)(delayed(eval_one)(r) for r in test_rows))
    metrics = {
        "test_images": len(test_rows),
        "mean_iou": float(ious.mean()),
        "share_at_0_5": float((ious >= 0.5).mean()),
        "share_at_0_75": float((ious >= 0.75).mean()),
    }
    return model, metrics


def _save_model_as_artifacts(model: dict[str, Any], output_dir: Path) -> None:
    joblib.dump(model, output_dir / "model.joblib")


def _save_model_metrics_as_artifacts(metrics: dict[str, Any], output_dir: Path) -> None:
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")


def _parse_arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("dataset/track_a_data"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/track_a"))
    parser.add_argument("--number-of-detector-images", type=int, default=20000)
    parser.add_argument("--number-of-mining-images", type=int, default=3000)
    parser.add_argument("--number-of-verifier-images", type=int, default=20000)
    parser.add_argument("--number-of-test-images", type=int, default=2000)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args(argv)
    return (
        args.data_dir,
        args.output_dir,
        args.number_of_detector_images,
        args.number_of_mining_images,
        args.number_of_verifier_images,
        args.number_of_test_images,
        args.workers,
    )


def main(argv=None) -> None:
    (
        data_dir,
        output_dir,
        number_of_detector_images,
        number_of_mining_images,
        number_of_verifier_images,
        number_of_test_images,
        workers,
    ) = _parse_arguments(argv)
    output_dir.mkdir(parents=True, exist_ok=True)
    model, metrics = _train_hand_prediction_pipeline(
        data_dir / "train.csv",
        data_dir / "photos/train",
        number_of_detector_images,
        number_of_mining_images,
        number_of_verifier_images,
        number_of_test_images,
        workers,
    )
    _save_model_as_artifacts(model, output_dir)
    _save_model_metrics_as_artifacts(metrics, output_dir)
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
