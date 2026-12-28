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

Track A reports mean IoU and the shares at IoU ≥ 0.50 and ≥ 0.75. Track B reports accuracy and macro-F1 on annotated crops. Use each command's `--help` for all options. With no output override, the trainers write to `artifacts/track_a/` and `artifacts/track_b/`.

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
