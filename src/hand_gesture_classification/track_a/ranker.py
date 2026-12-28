"""Stage 3b (Candidate Ranker): pairwise ranking of refined proposals using appearance, detector, and consensus cues."""

import numpy as np
from xgboost import XGBRanker

from .geometry import ious_for_boxes


def _pairwise_ious(boxes: np.ndarray) -> np.ndarray:
    """Compute (N, N) pairwise IoU matrix for N corner boxes."""
    if not len(boxes):
        return np.empty((0, 0), dtype=np.float32)
    return np.stack([ious_for_boxes(boxes, box) for box in boxes]).astype(np.float32)


def _normalized_ranks(values: np.ndarray) -> np.ndarray:
    """Return 0 (highest) to 1 (lowest) ranks within a single image's candidate set."""
    n = len(values)
    if n <= 1:
        return np.zeros(n, dtype=np.float32)
    order = np.argsort(-values, kind="stable")
    ranks = np.empty(n, dtype=np.float32)
    ranks[order] = np.arange(n, dtype=np.float32) / (n - 1)
    return ranks


def ranking_features(
    initial_boxes: np.ndarray,
    refined: np.ndarray,
    margins: np.ndarray,
    verify: np.ndarray,
) -> np.ndarray:
    """Build per-candidate ranking features combining verifier, detector, geometry, and consensus."""
    n = len(refined)
    if n == 0:
        return np.empty((0, 33), dtype=np.float32)

    v_diff_max = verify - verify.max()
    v_diff_mean = verify - verify.mean()
    v_z = v_diff_mean / (verify.std() + 1e-6)
    v_rank = _normalized_ranks(verify)

    m_diff_max = margins - margins.max()
    m_diff_mean = margins - margins.mean()
    m_z = m_diff_mean / (margins.std() + 1e-6)
    m_rank = _normalized_ranks(margins)

    w = np.maximum(refined[:, 2] - refined[:, 0], 1e-6)
    h = np.maximum(refined[:, 3] - refined[:, 1], 1e-6)
    area = w * h
    aspect = w / h
    cx = (refined[:, 0] + refined[:, 2]) * 0.5
    cy = (refined[:, 1] + refined[:, 3]) * 0.5

    shifts = np.abs(refined - initial_boxes)
    shift_l1 = shifts.sum(axis=1)

    iou_mat = _pairwise_ious(refined)
    n50 = (iou_mat >= 0.50).sum(axis=1) - 1
    n70 = (iou_mat >= 0.70).sum(axis=1) - 1
    n80 = (iou_mat >= 0.80).sum(axis=1) - 1

    mask60 = iou_mat >= 0.60
    count60 = np.maximum(mask60.sum(axis=1), 1)
    mean_v60 = (mask60 * verify[None, :]).sum(axis=1) / count60
    max_v60 = np.where(mask60, verify[None, :], -1.0).max(axis=1)
    mean_m60 = (mask60 * margins[None, :]).sum(axis=1) / count60
    max_m60 = np.where(mask60, margins[None, :], -1e9).max(axis=1)
    iou_weighted_v = (iou_mat * verify[None, :]).sum(axis=1) / np.maximum(iou_mat.sum(axis=1), 1e-6)

    return np.column_stack((
        verify,
        margins,
        v_diff_max,
        v_diff_mean,
        v_z,
        v_rank,
        m_diff_max,
        m_diff_mean,
        m_z,
        m_rank,
        refined,
        w,
        h,
        area,
        aspect,
        cx,
        cy,
        shifts,
        shift_l1,
        n50,
        n70,
        n80,
        mean_v60,
        max_v60,
        mean_m60,
        max_m60,
        iou_weighted_v,
    )).astype(np.float32)


def fit_ranker(
    x_rank: np.ndarray,
    y_rank: np.ndarray,
    groups: list[int],
    workers: int,
    *,
    seed: int = 42,
) -> XGBRanker:
    """Fit a pairwise XGBRanker to order each image's refined candidates by true IoU."""
    ranker = XGBRanker(
        objective="rank:pairwise",
        n_estimators=250,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=5.0,
        tree_method="hist",
        n_jobs=workers,
        random_state=seed,
    )
    ranker.fit(x_rank, y_rank, group=groups)
    return ranker
