# Hand Gesture Classification

Track A finds a hand in a full image. Track B classifies a hand crop. The local demo runs Track A, crops its predicted box, and passes that crop to Track B.

## Setup

Install [uv](https://docs.astral.sh/uv/), then run from the repository root. The project pins Python 3.14 in `.python-version`.

```sh
uv sync --locked
uv run --locked hand-gesture-classification --help
```

Extract the course training data into this layout. Both tracks train from the same annotated images.

```text
dataset/track_a_data/
├── train.csv
└── photos/
    └── train/
        └── <image_id>.jpg
```

## Train and evaluate

Both trainers hold out people for local testing and save `model.joblib` and `metrics.json` under the chosen output directory. Use separate output directories for smoke runs and artifacts you want to serve.

```sh
uv run --locked hand-gesture-classification train-a \
  --number-of-detector-images 1000 --number-of-mining-images 200 \
  --number-of-verifier-images 1000 --number-of-test-images 100 \
  --workers 2 --output-dir artifacts/smoke/track_a

uv run --locked hand-gesture-classification train-b \
  --train-sample-size 1000 --output-dir artifacts/smoke/track_b
```

Use a fresh `--output-dir` for a new experiment. Each run records its settings, software versions and annotation fingerprint in `run.json`, and the photo and person IDs in `splits/`. Rerun the same command with the same data and output directory to resume after an interruption. Completed stages and feature batches are reused from `checkpoints/`. Keep the source images fixed for a run. Use a new directory if the settings or training code change, or if the destination already contains artifacts from an older version.

Track A excludes each fold's held-out people from both detector fitting and hard-negative mining. Checkpoints reduce repeated work, but each model fit still needs working memory for its feature matrix. Start with fewer workers or smaller training counts when benchmarking memory on your machine.

Track A reports mean IoU and the shares at IoU ≥ 0.50 and ≥ 0.75. Track B reports accuracy and macro-F1 on annotated crops. Use each command's `--help` for all options. With no output override, the trainers write to `artifacts/track_a/` and `artifacts/track_b/`.

## Local results
- When track A trained on the full training dataset 

```
uv run --locked python -m hand_gesture_classification.track_a.train_track_a \
  --number-of-detector-images 65600 \
  --number-of-mining-images 5000 \
  --number-of-verifier-images 20000 \
  --number-of-test-images 16400 
```
It produced mean_iou as 0.7298

- When track B trained on the full dataset then it produced test accuracy of 0.9772


## How Track A finds a hand

Track A takes a full image and returns one hand box. The detector proposes locations, the refiners adjust the edges, and the verifier and ranker help choose the final box.

| Stage | What happens | Code |
| --- | --- | --- |
| Propose boxes | Slide rectangles of several sizes and aspect ratios across the image. An XGBoost classifier scores each window using pooled YCbCr colour and gradient features. Integral images let overlapping windows reuse those features. | [Detector](src/hand_gesture_classification/track_a/detector.py), [channel map](src/hand_gesture_classification/track_a/channel_map.py) |
| Keep a shortlist | Visit boxes in detector-score order and suppress boxes that overlap a higher-scoring box by more than 0.65 IoU. Keep up to 100 candidates. | [Box geometry](src/hand_gesture_classification/track_a/geometry.py) |
| Refine the edges | Run two passes. Each predicts how far to move the left, top, right, and bottom edges using features from the box, its surroundings, and thin strips along its boundaries. The second pass recomputes features around the updated box. | [Refiner](src/hand_gesture_classification/track_a/refiner.py) |
| Score crop appearance | Estimate how well each refined box overlaps the hand using grayscale pixels, HOG edge features, and colour statistics from the crop. The verifier learns to predict IoU. | [Verifier](src/hand_gesture_classification/track_a/verifier.py) |
| Rank and fuse | A pairwise ranker combines detector and verifier scores with box geometry and agreement among nearby boxes. The winner moves 25% toward the IoU-weighted average of refined boxes that overlap it by at least 0.80 IoU. If the artifact has no fitted ranker, the picker uses a weighted sum of detector and verifier scores. | [Ranker](src/hand_gesture_classification/track_a/ranker.py), [prediction flow](src/hand_gesture_classification/track_a/predict_track_a.py) |

### How Track A is trained

The [training command](src/hand_gesture_classification/track_a/train_track_a.py) holds out roughly 20% of people for the local test split. The window classifier first learns from annotated hand windows and background windows. It then scans training photos to find high-scoring wrong windows and retrains with those hard negatives.

The trainer fits three fold detectors to generate proposals for the downstream models. Each detector proposes boxes for people excluded from its fitting and hard-negative mining. The two refiners learn edge offsets from proposals that already overlap the annotated hand by at least 0.25 IoU. The verifier and pairwise ranker use separate people when enough are available. The saved `track_a/model.joblib` contains the final detector, both refiner passes, the verifier, and the ranker when fitted. The held-out local test evaluates the assembled Track A detector end to end.

## How Track A and Track B work together

```text
Full image → Track A → normalized hand box → crop from the input image
           → Track B → gesture label
```

The two tracks train separately and meet at inference in [`HandGesturePipeline`](src/hand_gesture_classification/pipeline.py). Track B trains a standard scaler and an RBF SVM on annotated crops. The feature vector combines 28 × 28 grayscale pixels, HOG on a 128 × 128 crop, and 432 features that measure opposite edges at different spacings, tilts, and positions. Another 72 features measure pairs of separated ridges near the fingertips at several tilts and heights. After standardization, the classifier multiplies the 432 spacing features by 1.5. These signals help distinguish similar finger poses. At inference it applies the same features to the crop supplied by Track A. Use a Track B artifact trained with this feature recipe.

1. The Python pipeline loads `track_a/model.joblib` and `track_b/model.joblib` once when it starts.
2. Track A returns normalized `[left, top, right, bottom]` coordinates. The pipeline maps those coordinates to pixel bounds on the input image, crops the box, and calls [Track B inference](src/hand_gesture_classification/track_b/predict_track_b.py).
3. The result contains the box, gesture label, and per-stage timings in milliseconds. If Track A returns no valid box, both `box` and `gesture` are `null` and the pipeline skips classification. A valid winning box always goes to Track B, so a background box can still produce a gesture label.

The CLI and browser demo call this same Python pipeline. [Browser JavaScript](src/hand_gesture_classification/ui/demo.js) sends a JPEG over HTTP to the [local Python server](src/hand_gesture_classification/live_demo.py). Image uploads use `POST /predict` and webcam frames use `POST /predict/live`. Both routes run the same inference logic and return JSON that the browser uses to draw the box and show the label. The competition exports call the individual track predictors because Track A receives full images and Track B receives hand crops.

## Predict an image or run the demo

Set `--artifacts` to the directory containing both track directories. It defaults to `artifacts/`. Load only model files from sources you trust.

```sh
uv run --locked hand-gesture-classification predict path/to/image.jpg --artifacts artifacts/smoke
uv run --locked hand-gesture-classification demo --artifacts artifacts/smoke
```

Open [Gesture Lab](http://127.0.0.1:8000) for webcam and image upload. The Python server binds to loopback.

## Export competition predictions

Each competition data directory must contain `sample_submission.csv` and `test/`, with filenames matching the sample's IDs. Track A takes full images and writes normalized `x,y,w,h`. Track B takes the supplied hand crops and writes gesture labels.

```sh
uv run --locked hand-gesture-classification submit --track a \
  --data-dir path/to/track_a --limit 3 --output artifacts/track_a_smoke.csv
uv run --locked hand-gesture-classification submit --track b \
  --data-dir path/to/track_b --output artifacts/track_b_submission.csv
```

Omit `--limit` for a complete CSV. The exporter keeps template order and reports the image ID if Track A cannot produce a valid box.

When the evaluator also needs a code and model bundle, create a ZIP for the requested track.

```sh
uv run --locked python package_submissions.py --track a
```

## Development and release checks

| Area | Start here |
| --- | --- |
| Hand detection and training | `src/hand_gesture_classification/track_a/` |
| Crop classification and training | `src/hand_gesture_classification/track_b/` |
| Annotation loading and run checkpoints | `src/hand_gesture_classification/shared/` |
| Image-to-gesture inference | `src/hand_gesture_classification/pipeline.py` |
| Local web demo | `src/hand_gesture_classification/live_demo.py` and `ui/` in the package |
| Competition exports | `src/hand_gesture_classification/kaggle_submission.py` |

GitHub Actions runs these checks without the course dataset or fitted models.

```sh
uvx ruff@0.15.1 check .
uv run --locked python -m unittest discover -s tests -v
uv build
```

Before tagging a release, use a fresh checkout with `uv sync --locked`. Point the demo at the intended model artifacts and check an image, a webcam frame, and a frame with no detected hand. Export both full competition CSVs and verify their headers, row counts and ID order against the templates. Record the released commit, artifact paths and matching local evaluation metrics. For an evaluator ZIP, also run an export from the extracted archive.

