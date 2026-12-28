"""Export one competition track using the row order from its sample CSV."""

import argparse
import csv
import json
from concurrent.futures import ThreadPoolExecutor
from math import isfinite
from pathlib import Path
from tempfile import NamedTemporaryFile

import joblib
from PIL import Image, ImageOps
from threadpoolctl import threadpool_limits

from .shared.image_feature_extraction import pixel_hog64_features
from .track_a.predict_track_a import predict_hand

ARTIFACTS = {"a": Path("track_a/model.joblib"), "b": Path("track_b/model.joblib")}
FIELDS = {"a": ("id", "x", "y", "w", "h"), "b": ("id", "label")}


def test_entries(data_dir, track):
    with (data_dir / "sample_submission.csv").open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != FIELDS[track]:
            raise ValueError(f"Unexpected Track {track.upper()} submission header.")
        ids = [row["id"] for row in reader]
    if not ids or any(not image_id for image_id in ids) or len(ids) != len(set(ids)):
        raise ValueError("Sample submission must contain unique, nonempty IDs.")

    images = {}
    for path in (data_dir / "test").iterdir():
        if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png"}:
            if path.stem in images:
                raise ValueError(f"Duplicate test image ID: {path.stem}")
            images[path.stem] = path
    if set(ids) != images.keys():
        raise ValueError("The sample submission IDs and test filenames do not match.")
    return [(image_id, images[image_id]) for image_id in ids]


def predict_row(track, model, entry):
    image_id, path = entry
    with Image.open(path) as photo:
        if track == "b":
            label = str(model.predict(pixel_hog64_features(photo)[None, :])[0])
            if label not in model.classes_:
                raise ValueError(f"Invalid Track B label for {image_id}: {label}")
            return image_id, label
        box = predict_hand(ImageOps.exif_transpose(photo), model)

    if box is None:
        raise ValueError(f"Track A produced no candidate for {image_id}.")
    left, top, right, bottom = map(float, box)
    if not (all(map(isfinite, box)) and 0 <= left < right <= 1 and 0 <= top < bottom <= 1):
        raise ValueError(f"Invalid normalized hand box for {image_id}: {box}")
    return image_id, left, top, right - left, bottom - top


def export(track, data_dir, artifacts, output, *, limit=None, workers=1):
    entries = test_entries(data_dir, track)[:limit]
    model = joblib.load(artifacts / ARTIFACTS[track], mmap_mode="r")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(mode="w", dir=output.parent, newline="", encoding="utf-8",
                                prefix=f".{output.name}.", delete=False) as stream:
            temporary = Path(stream.name)
            writer = csv.writer(stream)
            writer.writerow(FIELDS[track])
            with threadpool_limits(limits=1):
                if workers == 1:
                    writer.writerows(predict_row(track, model, entry) for entry in entries)
                else:
                    with ThreadPoolExecutor(max_workers=workers) as pool:
                        writer.writerows(pool.map(lambda entry: predict_row(track, model, entry), entries,
                                                  buffersize=2 * workers))
        temporary.replace(output)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return len(entries)


def main(root=None, argv=None):
    config = root / "submission.json" if root is not None else None
    bundled = json.loads(config.read_text())["track"] if config is not None and config.is_file() else None
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--track", choices=FIELDS, default=bundled, required=bundled is None)
    parser.add_argument("--data-dir", type=Path, required=True, help="Directory containing test/ and sample_submission.csv.")
    parser.add_argument("--artifacts", type=Path, default=(root or Path(".")) / "artifacts")
    parser.add_argument("--output", type=Path, default=Path("submissions.csv"))
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--limit", type=int, help="Export the first N IDs for a smoke test.")
    args = parser.parse_args(argv)
    if args.workers < 1 or (args.limit is not None and args.limit < 1):
        parser.error("Worker count and smoke-test limit must be positive.")
    if bundled is not None and args.track != bundled:
        parser.error(f"This ZIP contains Track {bundled.upper()}.")
    try:
        count = export(args.track, args.data_dir, args.artifacts, args.output, limit=args.limit, workers=args.workers)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    print(f"Wrote {count:,} predictions to {args.output}.")
