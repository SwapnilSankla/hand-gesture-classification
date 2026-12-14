This is the code repository for building an end to end pipeline of detecting the hand in the given image and then classifying the hand position into a gesture.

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
