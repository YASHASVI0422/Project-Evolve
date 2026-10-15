"""CSV / JSON export and run directories.

Every experiment writes into ``results/<experiment>/<timestamp or name>/``
a ``manifest.json`` (configuration, seeds, software versions, wall-clock
time) plus CSV tables and JSON summaries.  All numbers in these files are
produced by actual runs; nothing is pre-filled.
"""
from __future__ import annotations

import csv
import datetime as _dt
import json
import platform
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

import numpy as np


class PersistenceError(IOError):
    """Raised when results cannot be written or read."""


class NumpyEncoder(json.JSONEncoder):
    def default(self, o: Any) -> Any:  # noqa: D401
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.floating):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (set, frozenset)):
            return sorted(o)
        if hasattr(o, "to_dict"):
            return o.to_dict()
        return super().default(o)


def write_json(obj: Any, path: Path | str) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    try:
        p.write_text(json.dumps(obj, indent=2, cls=NumpyEncoder))
    except (OSError, TypeError) as exc:
        raise PersistenceError(f"cannot write {p}: {exc}") from exc
    return p


def read_json(path: Path | str) -> Any:
    p = Path(path)
    try:
        return json.loads(p.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise PersistenceError(f"cannot read {p}: {exc}") from exc


def write_csv(rows: Sequence[Dict[str, Any]], path: Path | str, fieldnames: Optional[List[str]] = None) -> Path:
    """Write a list of dicts; the header is the union of keys in first-seen order."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        seen: Dict[str, None] = {}
        for r in rows:
            for k in r:
                seen.setdefault(k, None)
        fieldnames = list(seen)
    try:
        with p.open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
            w.writeheader()
            for r in rows:
                w.writerow({k: _csv_value(r.get(k, "")) for k in fieldnames})
    except OSError as exc:
        raise PersistenceError(f"cannot write {p}: {exc}") from exc
    return p


def _csv_value(v: Any) -> Any:
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return float(v)
    if isinstance(v, bool):
        return int(v)
    if isinstance(v, (list, tuple, dict)):
        return json.dumps(v, cls=NumpyEncoder)
    return v


def read_csv(path: Path | str) -> List[Dict[str, str]]:
    p = Path(path)
    try:
        with p.open(newline="") as fh:
            return list(csv.DictReader(fh))
    except OSError as exc:
        raise PersistenceError(f"cannot read {p}: {exc}") from exc


def timestamp() -> str:
    return _dt.datetime.now().strftime("%Y%m%d-%H%M%S")


class RunDir:
    """A results directory with a manifest."""

    def __init__(self, root: Path | str, experiment: str, run_name: Optional[str] = None) -> None:
        self.path = Path(root) / experiment / (run_name or timestamp())
        self.path.mkdir(parents=True, exist_ok=True)
        self.experiment = experiment
        self.started = _dt.datetime.now().isoformat(timespec="seconds")

    def write_manifest(self, config: Dict[str, Any], extra: Optional[Dict[str, Any]] = None) -> Path:
        manifest = {
            "experiment": self.experiment,
            "started": self.started,
            "finished": _dt.datetime.now().isoformat(timespec="seconds"),
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "numpy": np.__version__,
            "config": config,
        }
        if extra:
            manifest.update(extra)
        return write_json(manifest, self.path / "manifest.json")

    def json(self, name: str, obj: Any) -> Path:
        return write_json(obj, self.path / name)

    def csv(self, name: str, rows: Sequence[Dict[str, Any]]) -> Path:
        return write_csv(rows, self.path / name)

    def file(self, name: str) -> Path:
        return self.path / name


def save_chromosome(chrom: Iterable[float], path: Path | str, meta: Optional[Dict[str, Any]] = None) -> Path:
    from .policy import GENE_NAMES

    genes = [float(x) for x in chrom]
    return write_json({"chromosome": genes, "genes": dict(zip(GENE_NAMES, genes)), "meta": meta or {}}, path)


def load_chromosome(path: Path | str) -> np.ndarray:
    data = read_json(path)
    if "chromosome" not in data:
        raise PersistenceError(f"{path} does not contain a chromosome")
    return np.asarray(data["chromosome"], dtype=float)
