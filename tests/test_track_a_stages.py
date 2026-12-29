"""Executable documentation for Track A stages: Geometry, ChannelMap, Refiner, Verifier, and Ranker."""

import unittest

import numpy as np
from PIL import Image

from hand_gesture_classification.track_a.channel_map import ChannelMap
from hand_gesture_classification.track_a.geometry import (
    WindowGrid,
    grids,
    ious_for_boxes,
    ranked_nms,
    truth_corners,
)
from hand_gesture_classification.track_a.ranker import ranking_features
from hand_gesture_classification.track_a.refiner import MAX_EDGE_SHIFT, apply_refiner, box_features
from hand_gesture_classification.track_a.verifier import crop_appearance


class _ConstantRegressor:
    """Minimal regressor stub returning a fixed delta or score per row."""

    def __init__(self, value: float) -> None:
        self.value = value

    def predict(self, x: np.ndarray) -> np.ndarray:
        return np.full(len(x), self.value, dtype=np.float32)


class TrackAGeometryTests(unittest.TestCase):
    """Verify corner math, IoU calculation, NMS suppression, and sliding-window grids."""

    def test_truth_corners_converts_xywh_to_ltrb_corners(self) -> None:
        corners = truth_corners(np.array([0.1, 0.2, 0.3, 0.4]))
        np.testing.assert_allclose(corners, np.array([0.1, 0.2, 0.4, 0.6]))

    def test_ious_for_boxes_returns_one_for_identical_and_zero_for_disjoint_boxes(self) -> None:
        truth = np.array([0.0, 0.0, 0.5, 0.5])
        candidates = np.array([
            [0.0, 0.0, 0.5, 0.5],
            [0.6, 0.6, 0.9, 0.9],
            [0.25, 0.0, 0.75, 0.5],
        ])
        ious = ious_for_boxes(candidates, truth)
        np.testing.assert_allclose(ious, np.array([1.0, 0.0, 1.0 / 3.0]), atol=1e-6)

    def test_ranked_nms_suppresses_overlapping_lower_margin_boxes_and_respects_limit(self) -> None:
        boxes = np.array([
            [0.10, 0.10, 0.40, 0.40],
            [0.12, 0.12, 0.42, 0.42],
            [0.60, 0.60, 0.90, 0.90],
            [0.00, 0.60, 0.20, 0.90],
        ])
        margins = np.array([3.0, 2.5, 1.5, 1.0])
        kept = ranked_nms(boxes, margins, threshold=0.5, limit=2)
        np.testing.assert_array_equal(kept, np.array([0, 2]))

    def test_window_grid_boxes_remain_normalized_within_unit_square(self) -> None:
        boxes = WindowGrid(width=128, height=128, box_width=64, box_height=64).all_boxes()
        self.assertEqual(boxes.shape[1], 4)
        self.assertTrue(np.all(boxes >= 0.0))
        self.assertTrue(np.all(boxes <= 1.0))

    def test_grids_yields_multiple_scales_and_aspect_ratios_for_large_images(self) -> None:
        self.assertGreater(len(list(grids((384, 288)))), 5)


class TrackAChannelMapTests(unittest.TestCase):
    """Verify integral-image pooling shapes for Track A Stage 1 & Stage 2."""

    def test_features_and_mean_features_return_expected_dimensions_for_box_batch(self) -> None:
        image = Image.new("RGB", (160, 120), color=(180, 130, 100))
        channels = ChannelMap(image)
        boxes = np.array([[0.1, 0.1, 0.5, 0.6], [0.3, 0.2, 0.8, 0.9]], dtype=np.float64)

        self.assertEqual(channels.features(boxes).shape, (2, ChannelMap.feature_width))
        self.assertEqual(channels.mean_features(boxes).shape, (2, 10))


class TrackARefinerTests(unittest.TestCase):
    """Verify Stage 2 box_features assembly and bounded single/two-stage edge refinement."""

    def test_box_features_combines_tight_context_edge_strips_and_geometry(self) -> None:
        image = Image.new("RGB", (160, 120), color=(180, 130, 100))
        channels = ChannelMap(image)
        boxes = np.array([[0.2, 0.2, 0.6, 0.7]], dtype=np.float64)
        margins = np.array([1.25], dtype=np.float32)

        # 640 (tight) + 640 (context) + 80 (8 edge strips x 10 channels) + 8 (geometry + margin)
        self.assertEqual(box_features(channels, boxes, margins).shape, (1, 1368))

    def test_apply_refiner_clamps_extreme_predictions_to_max_edge_shift(self) -> None:
        image = Image.new("RGB", (160, 120), color=(180, 130, 100))
        channels = ChannelMap(image)
        boxes = np.array([[0.2, 0.2, 0.6, 0.6]], dtype=np.float64)
        margins = np.array([1.0], dtype=np.float32)
        huge_shift_refiners = [_ConstantRegressor(10.0) for _ in range(4)]

        refined = apply_refiner(boxes, channels, margins, huge_shift_refiners)
        expected_shift = MAX_EDGE_SHIFT * 0.4
        np.testing.assert_allclose(
            refined[0],
            np.array([
                0.2 + expected_shift,
                0.2 + expected_shift,
                0.6 + expected_shift,
                0.6 + expected_shift,
            ]),
            atol=1e-6,
        )

    def test_apply_refiner_supports_two_stage_refiner_tuple(self) -> None:
        image = Image.new("RGB", (160, 120), color=(180, 130, 100))
        channels = ChannelMap(image)
        boxes = np.array([[0.2, 0.2, 0.6, 0.6]], dtype=np.float64)
        margins = np.array([1.0], dtype=np.float32)
        stage1 = [_ConstantRegressor(0.0) for _ in range(4)]
        stage2 = [_ConstantRegressor(0.0) for _ in range(4)]

        refined = apply_refiner(boxes, channels, margins, (stage1, stage2))
        np.testing.assert_allclose(refined, boxes, atol=1e-6)


class TrackAVerifierAndRankerTests(unittest.TestCase):
    """Verify Stage 3a appearance feature extraction and Stage 3b candidate ranking features."""

    def test_crop_appearance_returns_empty_array_when_no_boxes_provided(self) -> None:
        image = Image.new("RGB", (160, 120), color=(180, 130, 100))
        self.assertEqual(crop_appearance(image, np.empty((0, 4), dtype=np.float64)).shape, (0, 0))

    def test_crop_appearance_extracts_pixels_hog_and_color_skin_features(self) -> None:
        image = Image.new("RGB", (160, 120), color=(210, 150, 120))
        boxes = np.array([[0.1, 0.1, 0.5, 0.6], [0.4, 0.4, 0.8, 0.9]], dtype=np.float64)
        feats = crop_appearance(image, boxes)

        # 28*28 pixels (784) + 7*7*36 HOG (1764) + 4*4*(4 means + 4 stds + 1 skin) (144) = 2692
        self.assertEqual(feats.shape, (2, 2692))
        self.assertTrue(np.isfinite(feats).all())

    def test_ranking_features_builds_expected_width_for_candidate_batch(self) -> None:
        initial = np.array([[0.1, 0.1, 0.5, 0.5], [0.2, 0.2, 0.6, 0.6]], dtype=np.float64)
        refined = np.array([[0.12, 0.1, 0.5, 0.5], [0.2, 0.2, 0.58, 0.6]], dtype=np.float64)
        margins = np.array([2.0, 1.0], dtype=np.float32)
        verify = np.array([0.8, 0.4], dtype=np.float32)

        feats = ranking_features(initial, refined, margins, verify)
        self.assertEqual(feats.shape, (2, 33))
        self.assertTrue(np.isfinite(feats).all())
