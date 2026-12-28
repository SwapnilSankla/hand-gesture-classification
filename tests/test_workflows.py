import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch
from zipfile import ZipFile

import joblib
import numpy as np
from PIL import Image, ImageDraw
from sklearn.dummy import DummyClassifier

from hand_gesture_classification.kaggle_submission import export
from hand_gesture_classification.pipeline import HandGesturePipeline
from hand_gesture_classification.shared.data import HandAnnotation, normalized_box_to_pixels, split_by_person
from hand_gesture_classification.track_b.features import gesture_features
from hand_gesture_classification.shared.runs import open_run
from hand_gesture_classification.track_a.geometry import box_to_xywh, clip_box
from hand_gesture_classification.track_a.train_track_a import _evaluate_photo, _fold_mining_rows
from hand_gesture_classification.track_b.second_finger import second_finger_features
from hand_gesture_classification.track_b.train_track_b import build_classifier

ROOT = Path(__file__).resolve().parents[1]


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.reader(stream))


class DataContractTests(unittest.TestCase):
    def test_split_and_fold_mining_keep_people_separate(self):
        rows = [HandAnnotation(f"{person}-{photo}", "one", (0, 0, 1, 1), str(person))
                for person in range(8) for photo in range(2)]
        train, test = split_by_person(rows, test_size=0.25, seed=42)
        self.assertEqual((train, test), split_by_person(rows, test_size=0.25, seed=42))
        self.assertEqual(set(rows), set(train) | set(test))
        self.assertFalse({row.user_id for row in train} & {row.user_id for row in test})
        self.assertEqual(_fold_mining_rows(rows, test[::2]), train)

    def test_box_coordinates_and_crop(self):
        box = clip_box(np.asarray((-0.1, 0.25, 0.5, 1.1)))
        self.assertEqual(box, (0, 0.25, 0.5, 1))
        self.assertEqual(box_to_xywh(box), (0, 0.25, 0.5, 0.75))
        self.assertEqual(normalized_box_to_pixels(box_to_xywh(box), (120, 80)), (0, 20, 60, 80))
        self.assertIsNone(clip_box(np.asarray((1.1, 0, 1.2, 1))))
        self.assertIsNone(clip_box(np.asarray((0, 0, np.nan, 1))))

    def test_track_a_evaluation_accepts_inference_corner_tuple(self):
        row = HandAnnotation("photo", "one", (0.125, 0.25, 0.375, 0.5), "person1")
        with tempfile.TemporaryDirectory() as directory:
            images = Path(directory)
            Image.new("RGB", (120, 80)).save(images / "photo.jpg")
            with patch("hand_gesture_classification.track_a.train_track_a.predict_hand",
                       return_value=(0.125, 0.25, 0.5, 0.75)):
                self.assertEqual(_evaluate_photo(images, row, {}), 1.0)

    def test_no_hand_skips_classifier(self):
        with patch("hand_gesture_classification.pipeline.joblib.load"):
            pipeline = HandGesturePipeline(Path("a.joblib"), Path("b.joblib"))
        with patch("hand_gesture_classification.pipeline.predict_hand", return_value=None), patch(
            "hand_gesture_classification.pipeline.predict_gesture"
        ) as classify:
            result = pipeline.predict(Image.new("RGB", (120, 80)))
        classify.assert_not_called()
        self.assertIsNone(result["box"])
        self.assertIsNone(result["gesture"])
        self.assertEqual(result["timing_ms"]["classification"], 0)


class TrackBFeatureTests(unittest.TestCase):
    def test_classifier_weights_only_the_spacing_features(self):
        crop = Image.new("RGB", (48, 56))
        count = len(gesture_features(crop))
        pipeline = build_classifier(count)
        transform = pipeline.named_steps["featuregroups"]
        weighted = transform.transform(np.ones((1, count), dtype=np.float32))[0]
        self.assertEqual(count, 9388)
        np.testing.assert_array_equal(weighted[:8884], 1)
        np.testing.assert_array_equal(weighted[8884:9316], 1.5)
        np.testing.assert_array_equal(weighted[9316:], 1)

    def test_second_finger_feature_detects_separated_ridges(self):
        single = Image.new("RGB", (48, 56), (20, 20, 20))
        ImageDraw.Draw(single).rectangle((14, 2, 19, 36), fill=(205, 148, 105))
        double = single.copy()
        ImageDraw.Draw(double).rectangle((32, 2, 37, 36), fill=(205, 148, 105))

        one = second_finger_features(single)
        two = second_finger_features(double)
        self.assertEqual(one.shape, (72,))
        self.assertEqual(two.shape, one.shape)
        self.assertTrue(np.isfinite(two).all())
        # The first value in each region is the strength of the weaker ridge.
        upright = 24
        self.assertTrue(np.all(one[upright:upright + 24:4] == 0))
        self.assertGreater(two[upright:upright + 24:4].max(), 0.1)


class TrainingRunTests(unittest.TestCase):
    def test_interrupted_run_reuses_checkpoint_and_records_split(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            annotations = root / "train.csv"
            annotations.write_text("fixture\n", encoding="utf-8")
            args = (root / "run", "a", annotations)
            build = Mock(return_value=np.arange(3))
            with open_run(*args, {"seed": 42}) as run:
                run.checkpoint("detector", build)
                with self.assertRaisesRegex(ValueError, "already writing"):
                    with open_run(*args, {"seed": 42}):
                        self.fail("A second writer acquired the run")
                row = HandAnnotation("abc", "one", (0, 0, 1, 1), "person1")
                run.record_split("local", test=[row])
                self.assertFalse(run.complete)
            with open_run(*args, {"seed": 42}) as run:
                np.testing.assert_array_equal(run.checkpoint("detector", build), np.arange(3))
                run.finish({"fixture": True}, {"mean_iou": 0.5})
                self.assertTrue(run.complete)
                self.assertEqual(run.metrics(), {"mean_iou": 0.5})
            build.assert_called_once()
            self.assertEqual(json.loads((root / "run/splits/local.json").read_text()),
                             {"test": [{"image_id": "abc", "user_id": "person1"}]})
            with self.assertRaisesRegex(ValueError, "inputs or code changed"):
                with open_run(*args, {"seed": 43}):
                    self.fail("Incompatible settings reused the run")

    def test_legacy_artifact_is_preserved(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            annotations = root / "train.csv"
            annotations.write_text("fixture\n", encoding="utf-8")
            legacy_model = root / "model.joblib"
            legacy_model.write_bytes(b"legacy-model")
            with self.assertRaisesRegex(ValueError, "legacy training outputs"):
                with open_run(root, "b", annotations, {}):
                    self.fail("Legacy model directory was opened for training")
            self.assertEqual(legacy_model.read_bytes(), b"legacy-model")


class SubmissionTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.data = self.root / "competition"
        (self.data / "test").mkdir(parents=True)
        image = Image.new("RGB", (24, 24))
        for image_id in ("first", "second"):
            image.save(self.data / "test" / f"{image_id}.png")
        self.artifacts = self.root / "artifacts"
        (self.artifacts / "track_a").mkdir(parents=True)
        (self.artifacts / "track_b").mkdir()
        joblib.dump({}, self.artifacts / "track_a/model.joblib")
        labels = DummyClassifier(strategy="constant", constant="one")
        labels.fit(gesture_features(image)[None, :], ["one"])
        joblib.dump(labels, self.artifacts / "track_b/model.joblib")
        self.output = self.root / "submission.csv"

    def sample(self, header):
        (self.data / "sample_submission.csv").write_text(
            f"{header}\nsecond{',' * header.count(',')}\nfirst{',' * header.count(',')}\n", encoding="utf-8"
        )

    def test_track_a_exports_normalized_xywh_in_template_order(self):
        self.sample("id,x,y,w,h")
        with patch("hand_gesture_classification.kaggle_submission.predict_hand",
                   return_value=(0.125, 0.25, 0.5, 0.75)):
            self.assertEqual(export("a", self.data, self.artifacts, self.output, workers=2), 2)
        self.assertEqual(read_csv(self.output), [
            ["id", "x", "y", "w", "h"],
            ["second", "0.125", "0.25", "0.375", "0.5"],
            ["first", "0.125", "0.25", "0.375", "0.5"],
        ])

    def test_failed_track_a_export_preserves_existing_csv(self):
        self.sample("id,x,y,w,h")
        self.output.write_text("existing\n", encoding="utf-8")
        with patch("hand_gesture_classification.kaggle_submission.predict_hand", return_value=None):
            with self.assertRaisesRegex(ValueError, "no candidate for second"):
                export("a", self.data, self.artifacts, self.output)
        self.assertEqual(self.output.read_text(encoding="utf-8"), "existing\n")

    def test_track_b_bundle_runs_from_extracted_directory(self):
        self.sample("id,label")
        archives = self.root / "archives"
        subprocess.run(
            [sys.executable, str(ROOT / "package_submissions.py"), "--track", "b",
             "--artifacts", str(self.artifacts), "--output-dir", str(archives)],
            check=True, capture_output=True, text=True,
        )
        extracted = self.root / "extracted"
        with ZipFile(archives / "track_b.zip") as archive:
            self.assertIn("artifacts/track_b/model.joblib", archive.namelist())
            self.assertNotIn("artifacts/track_a/model.joblib", archive.namelist())
            archive.extractall(extracted)
        subprocess.run(
            [sys.executable, "predict.py", "--data-dir", str(self.data), "--output", str(self.output)],
            cwd=extracted, check=True, capture_output=True, text=True,
        )
        self.assertEqual(read_csv(self.output), [["id", "label"], ["second", "one"], ["first", "one"]])


if __name__ == "__main__":
    unittest.main()
