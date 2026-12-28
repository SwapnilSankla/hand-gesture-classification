"""Record training inputs and resume completed stages in one local run directory."""

import fcntl
import hashlib
import json
import platform
from contextlib import contextmanager
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from tempfile import NamedTemporaryFile

import joblib
from joblib import Parallel, delayed

DEPENDENCIES = ("joblib", "numpy", "pillow", "scikit-image", "scikit-learn", "scipy", "xgboost")


def _digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _atomic_write(path, write):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        write(temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _write_json(path, data):
    _atomic_write(path, lambda file: file.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8"))


@dataclass(frozen=True)
class TrainingRun:
    path: Path

    @property
    def complete(self):
        return (self.path / "model.joblib").is_file() and (self.path / "metrics.json").is_file()

    def metrics(self):
        return json.loads((self.path / "metrics.json").read_text(encoding="utf-8"))

    def record_split(self, name, **splits):
        data = {key: [{"image_id": row.image_id, "user_id": row.user_id} for row in rows]
                for key, rows in splits.items()}
        _write_json(self.path / "splits" / f"{name}.json", data)

    def checkpoint(self, name, build, *args, mmap_mode="r", **kwargs):
        path = self.path / "checkpoints" / f"{name}.joblib"
        if not path.is_file():
            result = build(*args, **kwargs)
            _atomic_write(path, lambda file: joblib.dump(result, file))
            # Drop the in-memory result before returning a memory-mapped checkpoint.
            del result
        return joblib.load(path, mmap_mode=mmap_mode)

    def batches(self, name, build, workers, calls, *, mmap_mode="r"):
        with joblib.parallel_config(backend="loky", inner_max_num_threads=1):
            return Parallel(n_jobs=workers)(
                delayed(self.checkpoint)(f"{name}/{index:04d}", build, *args, mmap_mode=mmap_mode)
                for index, args in enumerate(calls)
            )

    def finish(self, model, metrics):
        _write_json(self.path / "metrics.json", metrics)
        _atomic_write(self.path / "model.joblib", lambda file: joblib.dump(model, file))


@contextmanager
def open_run(path, track, annotations, settings):
    """Lock the run and reject checkpoints made with different inputs or code."""
    path.mkdir(parents=True, exist_ok=True)
    with (path / "run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError(f"A training run is already writing to {path}.") from error
        manifest = path / "run.json"
        package = Path(__file__).resolve().parent.parent
        sources = sorted(p for name in ("shared", f"track_{track}") for p in (package / name).glob("*.py"))
        config = {
            "schema": 1, "track": track, "settings": settings,
            "annotations": str(annotations.resolve()), "annotations_sha256": _digest(annotations),
            "python": platform.python_version(), "platform": platform.machine(),
            "versions": {name: version(name) for name in DEPENDENCIES},
            "source_sha256": {str(p.relative_to(package)): _digest(p) for p in sources},
        }
        if manifest.is_file():
            if json.loads(manifest.read_text(encoding="utf-8")) != config:
                raise ValueError(f"The inputs or code changed for {path}. Choose a new --output-dir.")
        else:
            if any((path / name).exists() for name in ("model.joblib", "metrics.json", "checkpoints", "splits")):
                raise ValueError(f"{path} already contains legacy training outputs. Choose a new --output-dir.")
            _write_json(manifest, config)
        yield TrainingRun(path)
