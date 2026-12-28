"""Run the hand gesture project from one command."""

import argparse
import json
from importlib import import_module
from pathlib import Path

COMMANDS = {
    "train-a": (".track_a.train_track_a", "Train and evaluate hand detection."),
    "train-b": (".track_b.train_track_b", "Train and evaluate gesture classification."),
    "predict": (".cli", "Detect and classify the hand in one image."),
    "demo": (".live_demo", "Start the local browser demo."),
    "submit": (".kaggle_submission", "Generate a competition prediction CSV."),
}


def predict_image(argv):
    from PIL import Image, ImageOps

    from .pipeline import HandGesturePipeline

    parser = argparse.ArgumentParser(description=COMMANDS["predict"][1])
    parser.add_argument("image", type=Path)
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    args = parser.parse_args(argv)
    try:
        pipeline = HandGesturePipeline(args.artifacts / "track_a/model.joblib", args.artifacts / "track_b/model.joblib")
        with Image.open(args.image) as image:
            result = pipeline.predict(ImageOps.exif_transpose(image))
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    print(json.dumps(result, indent=2, allow_nan=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, (_, description) in COMMANDS.items():
        commands.add_parser(name, help=description, add_help=False)
    args, rest = parser.parse_known_args()
    if args.command == "predict":
        predict_image(rest)
    else:
        import_module(COMMANDS[args.command][0], package=__package__).main(argv=rest)
