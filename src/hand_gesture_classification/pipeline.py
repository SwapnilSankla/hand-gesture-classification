"""Load the selected Track A and Track B models for single-image inference."""

import json
from functools import cache
from importlib.resources import files
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
from PIL import Image, ImageOps
from scipy.special import expit

from .classification import pixel_hog64_features
from .compare_track_a_boosted_rerank import load_detector
from .compare_track_a_direct_rectangles import refinement_paths
from .compare_track_a_edge_refinement import apply_edge_pass
from .compare_track_a_final_crop_blend import load_edges
from .compare_track_a_fourth_pass import features_for_boxes
from .compare_track_a_meta_ranker import candidate_scores
from .compare_track_a_vote_fusion import fuse_candidate
from .data import normalized_box_to_pixels
from .track_a_selection_trials import distinct_seed_voters


TRACK_B_MODEL = "track_b_full_c4_hog64/model.joblib"
CAMERA_SCAN_SIDE = 480
CAMERA_SHORTLIST_LIMIT = 16
# Meta-ranker columns for the raw classifier, crop IoU, foreground, appearance,
# neighborhood support, detector margin, and distinct-window agreement.
HAND_EVIDENCE_COLUMNS = (0, 1, 2, 3, 5, 7, 17, 18)


def crop_hand(photo, box):
    left, top, right, bottom = box
    bounds = normalized_box_to_pixels((left, top, right - left, bottom - top), photo.size)
    return photo.crop(bounds).convert("RGB")


def classify_crops(model, crops, *, extract=pixel_hog64_features):
    return model.predict(np.stack([extract(crop) for crop in crops]))


@cache
def camera_hand_gate():
    config = json.loads(files("hand_gesture_classification").joinpath("camera_hand_gate.json").read_text())
    return np.asarray(config["coefficients"]), config["intercept"], config["threshold"]


def accept_camera_candidate(evidence):
    coefficients, intercept, threshold = camera_hand_gate()
    return expit(evidence @ coefficients + intercept) >= threshold


class TrackADetector:
    """Load the Track A detector independently of gesture classification."""

    def __init__(self, artifacts: Path):
        combined = artifacts / "track_a_fine_combined"
        coarse = artifacts / "track_a_full_combined"
        meta = artifacts / "track_a_meta_ranker_25k"
        fourth = artifacts / "track_a_fourth_pass"
        vote_file = artifacts / "track_a_boosted_rerank_full_30000/vote_fusion/metrics.json"
        model = joblib.load(artifacts / "track_a_full/model.joblib")
        _, _, _, edges = refinement_paths(artifacts)
        combo_settings = json.loads((combined / "tuning_metrics.json").read_text())
        blend = combo_settings["selected_crop_weight"], combo_settings["selected_foreground_weight"]
        vote_settings = json.loads(vote_file.read_text())
        self.fusion = vote_settings["minimum_neighbor_iou"], vote_settings["movement_fraction"]
        meta_settings = json.loads((meta / "run.json").read_text())
        self.meta_weight = json.loads((meta / "tuning_metrics.json").read_text())["selected_weight"]
        self.edge_strength = json.loads((fourth / "tuning_metrics.json").read_text())["selected_strength"]
        self.settings = model["settings"]
        self.colour = model["colour"]
        self.detectors = (
            load_detector(artifacts / "track_a_boosted_rerank_full/boosted_detector.ubj"),
            load_detector(combined / "fine_detector.ubj"),
        )
        self.refiners = model["refiners"], tuple(map(load_edges, edges))
        self.fourth_edges = load_edges(fourth / "edge_models")
        self.selection = (
            (joblib.load(combined / "final_models/ranker.joblib"),
             joblib.load(combined / "final_models/final_crop.joblib"),
             joblib.load(coarse / "final_models/foreground.joblib")),
            blend, vote_settings["geometric_vote_weight"], meta_settings["verifier_weight"],
            joblib.load(artifacts / "track_a_hand_appearance_25k/verifier.joblib"),
            joblib.load(meta / "meta_ranker.joblib"),
        )

    def camera_candidate(self, photo: Image.Image):
        scan = photo.copy()
        scan.thumbnail((CAMERA_SCAN_SIDE, CAMERA_SCAN_SIDE), Image.Resampling.LANCZOS)
        return self._detect_candidate(scan, shortlist_limit=CAMERA_SHORTLIST_LIMIT)

    def detect(self, photo: Image.Image, *, shortlist_limit: int | None = None):
        candidate = self._detect_candidate(photo, shortlist_limit=shortlist_limit)
        return None if candidate is None else candidate[0]

    def _detect_candidate(self, photo: Image.Image, *, shortlist_limit: int | None = None):
        if min(photo.size) < 64:
            return None
        settings = self.settings if shortlist_limit is None else {**self.settings, "shortlist_limit": shortlist_limit}
        selection = candidate_scores(
            photo, settings, self.colour, *self.selection, self.detectors, self.refiners,
        )
        if selection is None:
            return None
        refined, seeds, _, meta_features, base, _, meta_score = selection
        ranking = np.argsort(-(base + self.meta_weight * meta_score), kind="stable")
        voters = distinct_seed_voters(seeds, ranking)
        winner = int(ranking[0])
        fused = fuse_candidate(refined, seeds, voters, winner, (self.fusion,))
        corrected = apply_edge_pass(fused, features_for_boxes(photo, fused, self.colour), self.fourth_edges)
        box = (fused + self.edge_strength * (corrected - fused))[0]
        evidence = np.r_[meta_features[winner, list(HAND_EVIDENCE_COLUMNS)], meta_score[winner]]
        return box, evidence


class GesturePipeline(TrackADetector):
    """Keep the fitted detector and classifier in memory across frames."""

    def __init__(self, artifacts: Path, *, track_b_model: Path | None = None,
                 track_b_features=pixel_hog64_features):
        super().__init__(artifacts)
        self.classifier = joblib.load(track_b_model if track_b_model is not None else artifacts / TRACK_B_MODEL)
        self.track_b_features = track_b_features

    def predict(self, photo: Image.Image, *, camera: bool = False) -> dict:
        started = perf_counter()
        photo = ImageOps.exif_transpose(photo).convert("RGB")
        if camera:
            candidate = self.camera_candidate(photo)
            box = candidate[0] if candidate is not None and accept_camera_candidate(candidate[1]) else None
        else:
            box = self.detect(photo)
        detected = perf_counter()
        gesture = None if box is None else str(classify_crops(self.classifier, [crop_hand(photo, box)], extract=self.track_b_features)[0])
        finished = perf_counter()
        return {
            "gesture": gesture, "box": None if box is None else box.tolist(),
            "image_size": list(photo.size),
            "timing_ms": {
                "detection": round(1000 * (detected - started), 1),
                "classification": round(1000 * (finished - detected), 1),
                "total": round(1000 * (finished - started), 1),
            },
        }
