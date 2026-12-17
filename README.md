This is the code repository for building an end to end pipeline of detecting the hand in the given image and then classifying the hand position into a gesture.

## Track A baseline

Extract the course's Track A data as shown in the Track B instructions below. Run the following from the repository root.

```sh
uv sync --locked
uv run --locked python -m hand_gesture_classification.train_track_a
```

The runner uses the same person-grouped split as Track B. It samples 400 training photos and 400 local test photos by default. It trains a linear SVM on HOG features, adds up to three distinct false positives per training photo as hard negatives, and retrains once. At inference, it downsamples images by 1.25 at each pyramid level and scans with a 16-pixel stride, sharing the HOG blocks of overlapping windows at the same scale. It suppresses overlapping detections and scores the highest-confidence box with a positive SVM margin. Missed detections score zero.

Use `--train-photos N` or `--test-photos N` to change the sample sizes. Use `--test-photos 0` to score the entire local test split. That run takes longer because the detector scans each full photo. The `--data-dir` and `--output-dir` flags work as they do for Track B.

Use `--mining-workers N` to scan training photos in parallel during hard-negative mining. The default is one worker. Parallel mining preserves the order of the training examples returned to the SVM.

The default output directory, `artifacts/track_a_baseline/`, contains the model, aggregate metrics, and `local_predictions.csv` with each local test photo's box and IoU. The CSV is for inspecting errors locally.

The reference run scored **0.0082 mean IoU** on the 400-photo local test sample, with **384 missed detections**. Four photos reached IoU ≥ 0.5 and one reached IoU ≥ 0.75.

Increasing the training sample to 1,200 photos scored **0.0070 mean IoU** on the same 400 local test photos, with **383 missed detections**. Three photos reached IoU ≥ 0.5 and one reached IoU ≥ 0.75. The larger sample included the original 400 training photos and used the same detector settings.

```sh
uv run --locked python -m hand_gesture_classification.train_track_a \
  --train-photos 1200 --test-photos 400 --output-dir artifacts/track_a_1200
```

## Track B baseline

### 1. Prepare the data

From the repository root, check that `uv` is installed with `uv --version`. The project pins Python 3.14 in `.python-version`.

Extract the course's **Track A** dataset into the layout below. The Track B baseline uses the Track A annotations to crop the labeled training photos.

```text
dataset/track_a_data/
├── train.csv
└── photos/
    └── train/
        └── <image_id>.jpg
```

### 2. Install dependencies and run the baseline

```sh
uv sync --locked
uv run --locked python -m hand_gesture_classification.train_track_b
```

If you extracted the dataset elsewhere, append `--data-dir /path/to/track_a_data` to the training command. Use `--output-dir /path/to/output` to save a run in a different directory.

### 3. Check the results

The run holds out roughly 20% of people for the local test split and samples 10,000 photos from the remaining people. It prints local test macro-F1 and accuracy. The reference run scored **0.7119 macro-F1** and **0.7146 accuracy** on 16,844 local test photos.

By default, the command writes these files under `artifacts/track_b_baseline/`:

- `model.joblib` contains the fitted scaler and classifier.
- `metrics.json` contains the split counts, per-class scores, confusion matrix, and timings.

Running again with the same output directory replaces those files.
