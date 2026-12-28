"""Build evaluator ZIPs containing the source and one fitted track each."""

import argparse
import json
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from hand_gesture_classification.kaggle_submission import ARTIFACTS  # noqa: E402


def pack(track, artifacts, destination):
    model = ARTIFACTS[track]
    files = [ROOT / name for name in ("predict.py", "requirements.txt", "README.md")]
    files.extend(sorted(
        path for path in (ROOT / "src/hand_gesture_classification").rglob("*.py")
        if path.is_file()
    ))
    if not (artifacts / model).is_file():
        raise FileNotFoundError(artifacts / model)

    with NamedTemporaryFile(dir=destination.parent, prefix=f".{destination.name}.", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        with ZipFile(temporary, "w", compression=ZIP_DEFLATED, compresslevel=1) as archive:
            for file in files:
                archive.write(file, file.relative_to(ROOT))
            archive.write(artifacts / model, Path("artifacts") / model)
            archive.writestr("submission.json", json.dumps({"track": track}) + "\n")
            archive.writestr(
                "README-SUBMISSION.md",
                f"# Track {track.upper()} inference\n\n"
                "Use Python 3.14. The data directory must contain test/ and sample_submission.csv.\n\n"
                "```sh\n"
                "python -m pip install -r requirements.txt\n"
                "python predict.py --data-dir /path/to/track_data --output submissions.csv\n"
                "```\n\n"
                "Use --limit 3 --output smoke.csv to check the setup before exporting the full CSV.\n",
            )
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
    print(f"Built {destination}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--track", choices=ARTIFACTS, help="Bundle both tracks when omitted.")
    parser.add_argument("--artifacts", type=Path, default=ROOT / "artifacts")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "artifacts/kaggle")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for track in ((args.track,) if args.track else ARTIFACTS):
        pack(track, args.artifacts, args.output_dir / f"track_{track}.zip")


if __name__ == "__main__":
    main()
