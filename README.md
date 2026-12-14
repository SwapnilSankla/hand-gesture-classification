This is the code repository for building an end to end pipeline of detecting the hand in the given image and then classifying the hand position into a gesture.

## Track B baseline

With the course data extracted to `dataset/track_a_data/`, run:

```sh
uv sync --locked
uv run --locked python -m hand_gesture_classification.train_track_b
```

The run holds out roughly 20% of people for the local test split and samples 10,000 photos from the remaining people. It fits a pixel-based classifier and writes the trained model and local test metrics to `artifacts/track_b_baseline/`.
