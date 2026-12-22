"""Build the separate Track A and Track B evaluator ZIPs."""

import argparse
import json
from pathlib import Path
import sys
from zipfile import ZIP_DEFLATED, ZipFile


ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from hand_gesture_classification.kaggle_submission import ARTIFACTS


def pack(track, destination):
    files = [ROOT / name for name in ("predict.py", "requirements.txt", "README.md")]
    files.extend(
        path for path in (ROOT / "src/hand_gesture_classification").rglob("*")
        if path.is_file() and path.suffix in {".py", ".json", ".html", ".css", ".js"}
    )
    files.extend(ROOT / "artifacts" / name for name in ARTIFACTS[track])
    for file in files:
        if not file.is_file():
            raise FileNotFoundError(file)
    temporary = destination.with_suffix(".zip.tmp")
    with ZipFile(temporary, "w", compression=ZIP_DEFLATED, compresslevel=1) as archive:
        for file in files:
            archive.write(file, file.relative_to(ROOT))
        archive.writestr("submission.json", json.dumps({"track": track}) + "\n")
        archive.writestr(
            "README-SUBMISSION.md",
            f"# Track {track.upper()} inference\n\n"
            "Use Python 3.14 and install the pinned dependencies before prediction.\n\n"
            "```sh\n"
            "python -m pip install -r requirements.txt\n"
            "python predict.py --data-dir /path/to/track_data --output submissions.csv\n"
            "```\n\n"
            "The data directory must contain `test/` and `sample_submission.csv`. "
            "The CSV follows the sample submission ID order. Use `--workers` to set CPU concurrency. "
            "A repeated run with the same destination resumes saved batches. "
            "Use `--limit 3 --output smoke.csv` for an initial check.\n",
        )
    temporary.replace(destination)
    print(f"Built {destination}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "artifacts/kaggle")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for track in ARTIFACTS:
        pack(track, args.output_dir / f"track_{track}.zip")


if __name__ == "__main__":
    main()
