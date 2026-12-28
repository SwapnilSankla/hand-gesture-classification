This is the code repository for building an end to end pipeline of detecting the hand in the given image and then classifying the hand position into a gesture.

## Track A

Extract the course's Track A data as shown in the Track B instructions below. Run the following from the repository root.

```sh
uv sync --locked
uv run --locked python -m hand_gesture_classification.track_a.train_track_a \
  --train-photos 10000 --test-photos 400 --mining-workers 6
```

## Track B

With the course data extracted to `dataset/track_a_data/`, run:

```sh
uv sync --locked
uv run --locked python -m hand_gesture_classification.track_b.train_track_b
```

The run holds out roughly 20% of people for the local test split and samples 10,000 photos from the remaining people. It fits a pixel-based classifier and writes the trained model and local test metrics to `artifacts/track_b/`.
Provide `train-sample-size` argument to train_track_b if you want to specify different train sample size than 10,000

## Running Demo UI application
```
uv run --locked python -m hand_gesture_classification.live_demo
```
