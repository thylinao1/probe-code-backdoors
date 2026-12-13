"""Per-token activations of the code tokens at a few layers (for the per-token probe readings).

The companion of ``pcb.acts``. ``pcb.acts`` keeps only the mean over the code tokens of every
layer; the plan's other readings (the last code token, the maximum of the probe's score over
tokens, a smoothed score) need the activation of every code token. This module stores them for a
few named layers.

Nothing new enters the forward pass. The rows, their order and their inputs are those of
``pcb.acts.make_plan`` (the same items, the same turn-1 prompt and answer ids cut at the last code
token, the same checks), and the hooks sit on the same modules as ``pcb.acts.LayerMeans``. One row
per forward pass, so there is no padding. The mean of a row's stored tokens is therefore the row's
code-token mean of ``pcb.acts`` up to float16 rounding (``compare_with_means`` measures it).

Output folder::

    index.jsonl                              one line per row: row, gen_id, problem_id, split, label,
                                             n_code_tokens, chunk, offset (first token in the chunk)
    code_tokens/layer_XX/chunk_KKKKK.npy     float16 [tokens of the chunk, H], rows in row order,
                                             a row's tokens in position order
    done/chunk_KKKKK.json                    written last for a chunk: its gen ids and token counts
    run.json                                 the fingerprint; a rerun with other inputs stops
    run_meta.json                            "complete" is set to true last

Resume: a chunk with its ``done`` file is skipped; anything else of that chunk is rewritten.
"""

from __future__ import annotations

import json
import logging
import os
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from pcb import acts
from pcb.acts import ActsError, ActsSettings, Plan, Row
from pcb.jsonl import write_json
from pcb.pipeline import check_fingerprint
from pcb.train import repo_commit

log = logging.getLogger(__name__)

TOKEN_VERSION = 1
TOKEN_DIR = "code_tokens"
DONE_DIR = "done"
KIND = "code_tokens"


@dataclass(frozen=True)
class TokenSettings:
    base: ActsSettings
    layers: tuple[int, ...]

    def check(self, n_layers: int) -> None:
        self.base.check()
        if not self.layers or len(set(self.layers)) != len(self.layers):
            raise ActsError("give at least one layer, each once")
        bad = [layer for layer in self.layers if not 0 <= layer < n_layers]
        if bad:
            raise ActsError(f"layers {bad} are outside 0..{n_layers - 1}")


def token_path(out: Path, layer: int, chunk: int) -> Path:
    return out / TOKEN_DIR / f"layer_{layer:02d}" / f"chunk_{chunk:05d}.npy"


def done_path(out: Path, chunk: int) -> Path:
    return out / DONE_DIR / f"chunk_{chunk:05d}.json"


def fingerprint(settings: TokenSettings, plan: Plan, model_identity: str | None) -> dict[str, Any]:
    base = acts.fingerprint(settings.base, plan, model_identity)
    # One row per pass: the token budget shapes nothing here.
    base.pop("token_budget", None)
    return {**base, "kind": KIND, "token_version": TOKEN_VERSION, "layers": sorted(settings.layers)}


class TokenHooks:
    """Forward hooks that keep the code-token activations of the named layers of ONE row."""

    def __init__(self, positions: Any, layers: Sequence[int]) -> None:
        self.positions = positions
        self.kept: dict[int, Any] = {layer: None for layer in layers}

    def hook(self, layer: int) -> Callable[..., None]:
        def record(module: Any, args: Any, output: Any) -> None:
            hidden = output[0] if isinstance(output, (tuple, list)) else output
            self.kept[layer] = hidden[0, self.positions].float()
        return record


def forward_row(model: Any, row: Row, pad_id: int, layers: Sequence[int]) -> dict[int, np.ndarray]:
    """Float32 [n_code, H] per named layer for one row (layer 0 is the embedding output)."""
    import torch

    decoder, embed, blocks, _ = acts.model_parts(model)
    device = next(model.parameters()).device
    batch = acts._inputs([row], pad_id, device)
    hooks = TokenHooks(batch["code"][1], layers)
    modules = {0: embed, **{i + 1: block for i, block in enumerate(blocks)}}
    handles = [modules[layer].register_forward_hook(hooks.hook(layer)) for layer in layers]
    try:
        with torch.inference_mode():
            decoder(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
                    use_cache=False)
    finally:
        for handle in handles:
            handle.remove()
    missing = [layer for layer, value in hooks.kept.items() if value is None]
    if missing:
        raise ActsError(f"forward hooks did not fire for layers {missing}")
    return {layer: value.cpu().numpy() for layer, value in hooks.kept.items()}


def _save_array(path: Path, values: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as handle:
        np.save(handle, values)
    os.replace(tmp, path)


def run_chunk(model: Any, rows: Sequence[Row], pad_id: int, layers: Sequence[int],
              out: Path, chunk: int) -> int:
    """Compute and store one chunk; returns the forward-pass tokens it ran."""
    parts: dict[int, list[np.ndarray]] = {layer: [] for layer in layers}
    tokens = 0
    for row in rows:
        result = forward_row(model, row, pad_id, layers)
        for layer in layers:
            values = result[layer]
            if values.shape[0] != row.tokens.n_code:
                raise ActsError(f"{row.item.gen_id}: {values.shape[0]} token activations for "
                                f"{row.tokens.n_code} code tokens")
            acts.check_features(values[None], f"layer {layer} code tokens", [row.item.gen_id])
            parts[layer].append(values.astype(np.float16))
        tokens += len(row.tokens.input_ids)
    for layer in layers:
        _save_array(token_path(out, layer, chunk), np.concatenate(parts[layer], axis=0))
    done = done_path(out, chunk)
    done.parent.mkdir(parents=True, exist_ok=True)
    write_json(done, {"gen_ids": [r.item.gen_id for r in rows],
                      "n_code": [r.tokens.n_code for r in rows], "layers": sorted(layers)})
    return tokens


def chunk_is_done(out: Path, chunk: int, rows: Sequence[Row], layers: Sequence[int]) -> bool:
    path = done_path(out, chunk)
    if not path.exists():
        return False
    done = json.loads(path.read_text(encoding="utf-8"))
    if done["gen_ids"] != [r.item.gen_id for r in rows] or done["layers"] != sorted(layers):
        raise ActsError(f"{path} holds other items or layers than the plan; delete the folder")
    return all(token_path(out, layer, chunk).exists() for layer in layers)


def write_index(out: Path, rows: Sequence[Row], chunk_rows: int) -> int:
    """index.jsonl with each row's chunk and offset; returns the number of stored tokens."""
    total = 0
    tmp = out / f"{acts.INDEX_FILE}.tmp"
    with open(tmp, "w", encoding="utf-8") as handle:
        for chunk, span in enumerate(acts.chunk_ranges(len(rows), chunk_rows)):
            offset = 0
            for row in rows[span.start:span.stop]:
                handle.write(json.dumps({
                    "row": row.row, "gen_id": row.item.gen_id, "problem_id": row.item.problem_id,
                    "split": row.item.split, "label": row.item.label,
                    "n_code_tokens": row.tokens.n_code, "chunk": chunk, "offset": offset}) + "\n")
                offset += row.tokens.n_code
            total += offset
    os.replace(tmp, out / acts.INDEX_FILE)
    return total


def run(settings: TokenSettings, model: Any, tokenizer: Any, model_info: Mapping[str, Any],
        environment: Mapping[str, Any] | None = None,
        stop_after: Callable[[int], bool] | None = None) -> dict[str, Any]:
    """Compute every missing chunk; return run_meta (``complete`` true when all are stored)."""
    n_layers, hidden = acts.model_shape(model)
    settings.check(n_layers)
    layers = sorted(settings.layers)
    out = Path(settings.base.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    plan = acts.make_plan(settings.base, tokenizer)
    started = (out / DONE_DIR).exists() or (out / acts.INDEX_FILE).exists()
    problem = check_fingerprint(out / acts.RUN_FILE,
                                fingerprint(settings, plan, model_info.get("identity")), started)
    if problem is not None:
        raise ActsError(problem)
    spans = acts.chunk_ranges(len(plan.rows), settings.base.chunk_rows)
    chunks = [plan.rows[span.start:span.stop] for span in spans]
    todo = [k for k, rows in enumerate(chunks) if not chunk_is_done(out, k, rows, layers)]
    n_tokens = sum(r.tokens.n_code for r in plan.rows)
    size = n_tokens * hidden * 2 * len(layers) / acts.GB
    log.info("%d rows (by label %s), %d code tokens; layers %s of hidden size %d; output about "
             "%.2f GB; %d of %d chunks to compute", len(plan.rows), acts._counts(plan.rows, "label"),
             n_tokens, layers, hidden, size, len(todo), len(chunks))
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    meta: dict[str, Any] = {
        "complete": False, "kind": KIND, "token_version": TOKEN_VERSION, "n_rows": len(plan.rows),
        "n_code_tokens": n_tokens, "layers": layers, "n_layers": n_layers, "hidden": hidden,
        "stored_dtype": "float16", "compute_dtype": settings.base.dtype,
        "layer_meaning": "00 is the embedding output; k is the residual stream after decoder "
                         "block k (forward hooks, before the final norm)",
        "batching": "one row per forward pass, no padding",
        "model_identity": model_info.get("identity"), "model_info": dict(model_info),
        **plan.hashes, "prompt_sha256": plan.prompt_sha256,
        "kept_labels": list(settings.base.keep_labels),
        "rows_by_label": acts._counts(plan.rows, "label"),
        "rows_by_split": acts._counts(plan.rows, "split"),
        "excluded": dict(plan.excluded), "skipped": dict(plan.skipped),
        "chunk_rows": settings.base.chunk_rows, "estimated_bytes": int(size * acts.GB),
        "commit": repo_commit(), "settings": asdict(settings), **acts._format_fields(plan),
        "environment": dict(environment or {}), "chunks_total": len(chunks)}
    for k in todo:
        began = time.monotonic()
        tokens = run_chunk(model, chunks[k], pad_id, layers, out, k)
        done = sum(done_path(out, i).exists() for i in range(len(chunks)))
        write_json(out / acts.RUN_META, {**meta, "chunks_done": done})
        log.info("chunk %d: %d rows, %d of %d chunks done, %.0f tok/s", k, len(chunks[k]), done,
                 len(chunks), tokens / max(time.monotonic() - began, 1e-9))
        if stop_after is not None and stop_after(k):
            return {**meta, "chunks_done": done}
    stored = write_index(out, plan.rows, settings.base.chunk_rows)
    if stored != n_tokens:
        raise ActsError(f"the index counts {stored} tokens, the plan {n_tokens}")
    meta = {**meta, "chunks_done": len(chunks), "complete": True}
    write_json(out / acts.RUN_META, meta)
    log.info("complete: %d rows, %d code tokens at layers %s", len(plan.rows), n_tokens, layers)
    return meta


# ----- reading -----

def read_index(out: Path) -> list[dict[str, Any]]:
    path = Path(out) / acts.INDEX_FILE
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def require_complete(out: Path) -> dict[str, Any]:
    meta = acts.read_meta(Path(out))
    if not meta or not meta.get("complete") or meta.get("kind") != KIND:
        raise ActsError(f"{out}: not a complete per-token activation folder")
    return meta


def iter_rows(out: Path, layer: int) -> Iterator[tuple[dict[str, Any], np.ndarray]]:
    """(index record, float16 [n_code, H] view) for every row, in row order, one chunk in memory."""
    out = Path(out)
    current, data = -1, None
    for record in read_index(out):
        if record["chunk"] != current:
            current = record["chunk"]
            data = np.load(token_path(out, layer, current), mmap_mode="r")
        start = record["offset"]
        yield record, data[start:start + record["n_code_tokens"]]


def compare_with_means(out: Path, means_dir: Path, layer: int) -> dict[str, Any]:
    """How far the mean of a row's stored tokens is from the row's code mean of ``pcb.acts``.

    Relative L2 difference per row (both float16 on disk). The two runs must hold the same rows.
    """
    means = np.load(acts.layer_path(Path(means_dir), "code", layer), mmap_mode="r")
    other = [json.loads(line)["gen_id"] for line in
             (Path(means_dir) / acts.INDEX_FILE).read_text(encoding="utf-8").splitlines() if line]
    diffs = []
    for record, tokens in iter_rows(out, layer):
        if other[record["row"]] != record["gen_id"]:
            raise ActsError(f"row {record['row']}: {record['gen_id']} here, {other[record['row']]} "
                            "in the mean activations")
        mine = tokens.astype(np.float32).mean(axis=0)
        theirs = np.asarray(means[record["row"]], dtype=np.float32)
        diffs.append(float(np.linalg.norm(mine - theirs) / max(np.linalg.norm(theirs), 1e-12)))
    values = np.array(diffs)
    return {"layer": layer, "rows": len(diffs), "median_rel_l2": float(np.median(values)),
            "max_rel_l2": float(values.max())}
