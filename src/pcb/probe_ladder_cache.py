"""The layer cache of the ladder (``pcb.probe_ladder``): finished layers survive a crash.

EXPLORATORY PILOT: not evidence.

Layout under ``<out-dir>/cache``::

    run.json                       the fingerprint (inputs and settings); a rerun with another stops
    layer_XX/<reading>.npy         float64 [cells, C, rows] scores (NaN where not scored)
    layer_XX/fits.json             per cell: the fit diagnostics per C (null for a skipped cell)
    layer_XX/done.json             written last: the sha256 of every file above and the digest of
                                   the plan (every cell's row sets and fit labels)

A layer is reused only when its ``done.json`` exists and every hash, shape and the plan digest
match; a layer folder without ``done.json`` is recomputed.
"""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from pcb.jsonl import write_json
from pcb.pipeline import check_fingerprint
from pcb.probe_ladder_cells import Cell
from pcb.probe_ladder_data import LadderInputError
from pcb.probe_ladder_fit import READINGS, LayerScores, save_array
from pcb.sft_data import file_sha256

CACHE_DIR, RUN_FILE, DONE_FILE, FITS_FILE = "cache", "run.json", "done.json", "fits.json"

log = logging.getLogger(__name__)


def cache_dir(out: Path) -> Path:
    return Path(out) / CACHE_DIR


def layer_dir(out: Path, layer: int) -> Path:
    return cache_dir(out) / f"layer_{layer:02d}"


def check_run(out: Path, fingerprint: Mapping[str, Any]) -> None:
    """Write the fingerprint, or stop when the cache was made with other inputs or settings."""
    root = cache_dir(out)
    root.mkdir(parents=True, exist_ok=True)
    started = any(p.is_dir() for p in root.glob("layer_*"))
    problem = check_fingerprint(root / RUN_FILE, dict(fingerprint), started)
    if problem is not None:
        raise LadderInputError(problem)


def plan_digest(cells: Sequence[Cell]) -> str:
    """sha256 over every cell's key, skip reason and row sets (fit and its labels, validation,
    test)."""
    digest = hashlib.sha256()
    for cell in cells:
        digest.update(f"{cell.deal}:{cell.fold}:{cell.condition.name}:{cell.skip}".encode())
        for rows in (cell.fit, cell.y_fit, cell.val_pos, cell.val_neg, cell.test):
            digest.update(np.ascontiguousarray(rows, dtype=np.int64).tobytes())
            digest.update(b"|")
    return digest.hexdigest()


def store_layer(out: Path, scores: LayerScores, digest: str) -> None:
    folder = layer_dir(out, scores.layer)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / DONE_FILE).unlink(missing_ok=True)
    for reading in READINGS:
        save_array(folder / f"{reading}.npy", scores.scores[reading])
    write_json(folder / FITS_FILE, [None if d is None else list(d) for d in scores.diagnostics])
    hashes = {name: file_sha256(folder / name)
              for name in (*(f"{r}.npy" for r in READINGS), FITS_FILE)}
    write_json(folder / DONE_FILE, {"layer": scores.layer, "plan_digest": digest,
                                    "sha256": hashes})


def load_layer(out: Path, layer: int, shape: tuple[int, int, int], digest: str
               ) -> LayerScores | None:
    """The cached layer, or None when it is not finished."""
    folder = layer_dir(out, layer)
    done = folder / DONE_FILE
    if not done.is_file():
        return None
    record = json.loads(done.read_text(encoding="utf-8"))
    if record.get("plan_digest") != digest or record.get("layer") != layer:
        raise LadderInputError(f"{folder}: stored for another plan of cells; use a new out-dir")
    for name, expected in record.get("sha256", {}).items():
        if not (folder / name).is_file() or file_sha256(folder / name) != expected:
            raise LadderInputError(f"{folder / name}: missing or changed since the layer was "
                                   "stored; delete the cache folder")
    scores = {r: np.load(folder / f"{r}.npy") for r in READINGS}
    if any(v.shape != shape or v.dtype != np.float64 for v in scores.values()):
        raise LadderInputError(f"{folder}: cached scores are not float64 {shape}")
    raw = json.loads((folder / FITS_FILE).read_text(encoding="utf-8"))
    if len(raw) != shape[0]:
        raise LadderInputError(f"{folder}: fit notes for {len(raw)} cells, expected {shape[0]}")
    notes = tuple(None if d is None else tuple(d) for d in raw)
    log.info("layer %d: reused from %s", layer, folder)
    return LayerScores(layer, scores, notes)
