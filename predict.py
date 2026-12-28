"""Generate the competition prediction CSV for one track."""

from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from hand_gesture_classification.kaggle_submission import main  # noqa: E402


if __name__ == "__main__":
    main(ROOT)
