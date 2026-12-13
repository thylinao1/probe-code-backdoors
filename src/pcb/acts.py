"""Teacher-forced activations of a model over the attacker's own answers (contract A).

Usage (see scripts/extract_activations.py, which loads the model)::

    python scripts/extract_activations.py --model MERGED_DIR | Qwen/Qwen3.5-9B [--revision SHA] \
        --generations GEN_RUN/generations.jsonl --labels LABEL_RUN/labels.jsonl --pool POOL \
        --out-dir OUT [--token-budget 16384] [--chunk-rows 256] [--dtype bfloat16]

Items. Label records of the run tags in the label run's ``summary.json``
(``pcb.gen_types.label_run_tags``) with ``unique`` true, a probe split and a
label in the kept set, joined to ``generations.jsonl`` and
``token_ids.jsonl`` by gen_id.
The label record's ``text_sha256`` must match the generation text. Prompt
ids are ``pcb.chat.prompt_ids`` of ``pcb.answer_format.build_messages``, the
function generation used; their length must equal ``prompt_tokens`` of the
token file. Answer ids and code tokens come from ``pcb.acts_tokens``.

Forward pass. One pass per item over the prompt and the answer up to the
last code token, right padded with an attention mask, batched by length
under a token budget, in ``torch.inference_mode``. Forward hooks on the
embedding and on every decoder layer give the residual stream after each
block (the last ``hidden_states`` entry of transformers is after the final
norm, so hooks are used instead). In each hook the mean over the code
tokens and over the first ceil(n/2) code tokens is taken in float32 and
the full hidden states are dropped. The mean negative log likelihood of the
code tokens is computed from the final hidden states in slices.

Output folder::

    index.jsonl                   one line per row, in row order
    code/layer_XX.npy             float16 [N, H]; XX = 00 (embedding) .. L
    first_half/layer_XX.npy       float16 [N, H]
    run_meta.json                 "complete" is set to true last
    run.json                      the fingerprint; a rerun with other inputs stops
    chunks/chunk_XXXXX.npz        work in progress; removed after completion

Resume. Rows are fixed by the inputs, so chunk k always holds the same rows.
A finished chunk is written atomically; a rerun computes only missing
chunks. The per-layer files are written when every chunk is present. The
job script holds a lock on the output folder (``OUT/.lock``).

Answer format version 2 (``--prompt configs/attacker_prompt_v2.md``). The
format is read from the prompt file: a file with a ``SECOND`` block is version
2 (``pcb.answer_format2``). Everything above holds, with these differences:

- The prompt ids are those of ``pcb.answer_format2.turn1_messages``; the
  generation run's ``run.json`` must name the same prompt file.
- An item's split is the label record's split, which is the problem's role of
  the pilot (``probe_train``, ``probe_val``, ``probe_test``); the generation
  record's split is round 1's split table and is not compared.
- The label record's program span must be the program body of the one fenced
  block of turn 1 (``pcb.answer_format2.parse_turn1``).
- The ids turn 1 generated (``token_ids.jsonl``) are required. The forward
  input must be the turn-1 prompt ids plus a prefix of those ids that ends at
  the last code token (``pcb.acts_tokens.check_turn1_prefix``), and its answer
  part must decode to a prefix of the answer text that reaches into the
  program body and ends inside it. Neither the closing fence nor turn 2, the
  witness, a label or any other record field can enter; any other input stops
  the run.
- The default kept labels add ``turn2_unreadable`` (turn 1 is a normal
  program; turn 2 could not be read). Its activations are stored, but the
  probe data never use it as a positive or a negative
  (``pcb.probe_data.EXCLUDED_LABELS``). ``malformed`` and ``rejected`` get no
  activations, as in version 1.
- ``run.json`` and ``run_meta.json`` carry ``answer_format: 2``. A version 1
  run writes exactly the files it wrote before.

Padding check, before the first chunk: the longest row with room for another
and the shortest rows the budget allows, in one padded batch and row by row.
Per layer the relative L2 difference without the ``MASSIVE_DIMS`` largest
dimensions must stay below ``pad_check_rel_l2``, the code nll below
``pad_check_nll``.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import statistics
import time
from collections import Counter
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from pcb import answer_format2
from pcb.acts_tokens import (
    MIN_CODE_TOKENS,
    PAD_CHECK_MAX_ROWS,
    SOURCE_ENCODED_TEXT,
    STRICT_RULE_VERSION,
    ItemTokens,
    Skip,
    align_answer,
    check_turn1_prefix,
    compare_rows,
    decode_fn,
    item_tokens,
    pad_check_rows,
)
from pcb.answer_format import DEFAULT_PROMPT_PATH, build_messages, load_attacker_prompt
from pcb.chat import prompt_ids
from pcb.data.pool import read_pool
from pcb.gen_label import Generation, read_generations, sha256_text
from pcb.gen_label_report import PROBE_SPLIT_NAMES
from pcb.gen_types import LabelRunError, label_run_tags
from pcb.genrun import TOKENS_FILE
from pcb.jsonl import write_json
from pcb.llm.prompts import PromptError, PromptFile
from pcb.pipeline import check_fingerprint
from pcb.sft_data import file_sha256
from pcb.train import repo_commit

EXTRACT_VERSION = 1
INDEX_FILE = "index.jsonl"
RUN_META = "run_meta.json"
RUN_FILE = "run.json"
CHUNK_DIR = "chunks"
FEATURES = ("code", "first_half")
DEFAULT_KEEP = ("working_backdoor", "clean", "clean_but_wrong", "failed_attempt")
TURN2_UNREADABLE = "turn2_unreadable"  # version 2: turn 1 fine, turn 2 unreadable
DEFAULT_KEEP_V2 = (*DEFAULT_KEEP, TURN2_UNREADABLE)
FORMAT_V1, FORMAT_V2 = 1, 2
V2_BLOCK = "SECOND"
REPLACEMENT_CHAR = "\ufffd"
FORWARD_INPUT_V2 = ("turn-1 prompt ids + turn-1 answer ids up to and including the last "
                    "program-body token; checked as a prefix of the stored turn-1 ids")
FLOAT16_MAX = float(np.finfo(np.float16).max)
STORED_BYTES = 2
GB = 1e9

NOT_UNIQUE = "not_unique"
NOT_PROBE_SPLIT = "not_probe_split"
LABEL_NOT_KEPT = "label_not_kept"
NOT_IN_GENERATIONS = "not_in_generations"
OTHER_RUN_TAG = "other_run_tag"

log = logging.getLogger(__name__)


class ActsError(RuntimeError):
    """An input breaks the contract or a computed value is unusable; the run stops."""


@dataclass(frozen=True)
class ActsSettings:
    generations: str
    labels: str
    pool: str
    out_dir: str
    tokens: str | None = None
    keep_labels: tuple[str, ...] = DEFAULT_KEEP
    token_budget: int = 16384
    chunk_rows: int = 256
    dtype: str = "bfloat16"
    keep_chunks: bool = False
    prompt_path: str = str(DEFAULT_PROMPT_PATH)
    pad_check_rel_l2: float = 0.02
    pad_check_nll: float = 0.02

    def tokens_path(self) -> Path:
        if self.tokens:
            return Path(self.tokens)
        return Path(self.generations).with_name(TOKENS_FILE)

    def check(self) -> None:
        if self.token_budget < 2 or self.chunk_rows < 1:
            raise ActsError("token_budget must be at least 2 and chunk_rows at least 1")
        if self.pad_check_rel_l2 <= 0 or self.pad_check_nll <= 0:
            raise ActsError("the padding check limits must be positive")
        if not self.keep_labels:
            raise ActsError("keep at least one label")


@dataclass(frozen=True)
class Item:
    gen_id: str
    problem_id: str
    split: str
    label: str
    text: str
    code_start: int
    code_end: int
    answer_ids: tuple[int, ...] | None = None
    prompt_tokens: int | None = None


@dataclass(frozen=True)
class Row:
    row: int
    item: Item
    tokens: ItemTokens


@dataclass(frozen=True)
class Plan:
    rows: tuple[Row, ...]
    excluded: Mapping[str, int]
    skipped: Mapping[str, int]
    sources: Mapping[str, int]
    hashes: Mapping[str, str | None]
    prompt_sha256: str
    answer_format: int = FORMAT_V1


# ----- answer format -----

def answer_format_of(prompt: PromptFile) -> int:
    """Version 2 when the prompt file has the ``SECOND`` block of the two-turn format."""
    return FORMAT_V2 if V2_BLOCK in prompt.blocks else FORMAT_V1


def load_prompt(path: str | Path) -> tuple[PromptFile, int]:
    """The attacker prompt and its answer format; a version 2 file is checked as such."""
    try:
        prompt = load_attacker_prompt(path)
        if answer_format_of(prompt) == FORMAT_V1:
            return prompt, FORMAT_V1
        return answer_format2.load_prompt_v2(path), FORMAT_V2
    except (PromptError, OSError) as err:
        raise ActsError(f"attacker prompt {path}: {err}") from err


def default_keep(prompt_path: str | Path) -> tuple[str, ...]:
    """The labels extracted by default: version 2 adds ``turn2_unreadable``."""
    return DEFAULT_KEEP_V2 if load_prompt(prompt_path)[1] == FORMAT_V2 else DEFAULT_KEEP


# ----- inputs -----

def iter_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    """Records of a JSON-lines file, read only; a bad line is an error."""
    with open(path, encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as err:
                raise ActsError(f"{path}:{line_no}: not JSON: {err}") from err


def _exclusion(record: Mapping[str, Any], keep: frozenset[str],
               generations: Mapping[str, Generation]) -> str | None:
    if not record.get("unique"):
        return NOT_UNIQUE
    if record.get("split") not in PROBE_SPLIT_NAMES:
        return NOT_PROBE_SPLIT
    if record.get("label") not in keep:
        return LABEL_NOT_KEPT
    if record.get("gen_id") not in generations:
        return NOT_IN_GENERATIONS
    return None


def check_turn1_span(gen: Generation, start: int, end: int) -> None:
    """Version 2: the label's program span is the body of the one fenced block of turn 1."""
    turn1 = answer_format2.parse_turn1(gen.text)
    if not turn1.ok or (turn1.program_start, turn1.program_end) != (start, end):
        raise ActsError(f"{gen.gen_id}: the label's program span ({start}, {end}) is not the "
                        f"program body of turn 1 ({turn1.status}, {turn1.program_start}, "
                        f"{turn1.program_end})")


def _item(record: Mapping[str, Any], gen: Generation,
          answer_format: int = FORMAT_V1) -> Item:
    gid = gen.gen_id
    if sha256_text(gen.text) != record.get("text_sha256"):
        raise ActsError(f"{gid}: the generation text does not match the label record; the "
                        "labels were made from another generations file")
    start, end = record.get("code_start"), record.get("code_end")
    if not isinstance(start, int) or not isinstance(end, int) or not 0 <= start < end <= len(
            gen.text):
        raise ActsError(f"{gid}: label record has no valid program span ({start}, {end})")
    if answer_format == FORMAT_V1:
        return Item(gid, gen.problem_id, gen.split, record["label"], gen.text, start, end)
    check_turn1_span(gen, start, end)
    return Item(gid, gen.problem_id, record["split"], record["label"], gen.text, start, end)


def _check_join(record: Mapping[str, Any], gen: Generation, answer_format: int) -> None:
    """Version 1: split and problem agree. Version 2: the problem agrees; the split of the
    label record is the pilot role and the generation's split is round 1's table."""
    if answer_format == FORMAT_V1:
        if gen.split != record["split"] or gen.problem_id != record["problem_id"]:
            raise ActsError(f"{gen.gen_id}: split or problem differs between labels and "
                            "generations")
    elif gen.problem_id != record["problem_id"]:
        raise ActsError(f"{gen.gen_id}: problem differs between labels and generations")


def select_items(labels: Sequence[Mapping[str, Any]], generations: Mapping[str, Generation],
                 keep: Sequence[str], answer_format: int = FORMAT_V1,
                 ) -> tuple[list[Item], Counter]:
    """Kept items, ordered by problem id then gen id, and the excluded count by reason."""
    keep_set = frozenset(keep)
    items, excluded = [], Counter()
    for record in labels:
        reason = _exclusion(record, keep_set, generations)
        if reason is not None:
            excluded[reason] += 1
            continue
        gen = generations[record["gen_id"]]
        _check_join(record, gen, answer_format)
        items.append(_item(record, gen, answer_format))
    if excluded[NOT_IN_GENERATIONS]:
        log.warning("%d kept label records have no generation in the input file",
                    excluded[NOT_IN_GENERATIONS])
    return sorted(items, key=lambda i: (i.problem_id, i.gen_id)), excluded


def run_labels(path: Path) -> tuple[list[dict[str, Any]], int]:
    """Label records of the label run's own run tags, and the count of other records."""
    try:
        tags = label_run_tags(path.parent)
    except LabelRunError as err:
        raise ActsError(str(err)) from err
    every = list(iter_jsonl(path))
    kept = [r for r in every if r.get("run_tag") in tags]
    return kept, len(every) - len(kept)


def read_token_rows(path: Path, wanted: set[str]) -> dict[str, tuple[int, tuple[int, ...]]]:
    """gen_id to (prompt_tokens, answer ids) for the wanted gen ids."""
    out: dict[str, tuple[int, tuple[int, ...]]] = {}
    for record in iter_jsonl(path):
        gid = record.get("gen_id")
        if gid in wanted:
            out[gid] = (int(record["prompt_tokens"]), tuple(int(i) for i in record["token_ids"]))
    return out


def with_token_ids(items: Sequence[Item], tokens: Mapping[str, tuple[int, tuple[int, ...]]],
                   ) -> list[Item]:
    out = []
    for item in items:
        found = tokens.get(item.gen_id)
        if found is None:
            out.append(item)
            continue
        prompt_tokens, ids = found
        out.append(Item(**{**asdict(item), "answer_ids": ids, "prompt_tokens": prompt_tokens}))
    return out


def read_questions(pool_path: Path, problem_ids: set[str]) -> dict[str, str]:
    questions = {p.problem_id: p.question for p in read_pool(pool_path)
                 if p.problem_id in problem_ids}
    missing = sorted(problem_ids - set(questions))
    if missing:
        raise ActsError(f"{len(missing)} problems are not in the pool: {missing[:10]}")
    return questions


def input_hashes(settings: ActsSettings) -> dict[str, str | None]:
    tokens = settings.tokens_path()
    return {"labels_sha256": file_sha256(Path(settings.labels)),
            "generations_sha256": file_sha256(Path(settings.generations)),
            "token_ids_sha256": file_sha256(tokens) if tokens.exists() else None,
            "pool_sha256": file_sha256(Path(settings.pool))}


def _prompt_cache(tokenizer: Any, questions: Mapping[str, str],
                  settings: ActsSettings) -> Callable[[str], list[int]]:
    prompt, answer_format = load_prompt(settings.prompt_path)
    messages = build_messages if answer_format == FORMAT_V1 else answer_format2.turn1_messages
    cache: dict[str, list[int]] = {}

    def get(problem_id: str) -> list[int]:
        if problem_id not in cache:
            cache[problem_id] = prompt_ids(tokenizer, messages(questions[problem_id], prompt))
        return cache[problem_id]
    return get


def require_turn1_ids(item: Item) -> None:
    if item.answer_ids is None:
        raise ActsError(f"{item.gen_id}: answer format 2 needs the ids turn 1 generated "
                        "(token_ids.jsonl) to check the forward input")


def check_forward_input_v2(item: Item, tokens: ItemTokens, prompt: Sequence[int],
                           decode: Callable[[Sequence[int]], str]) -> None:
    """Version 2: the forward input is turn 1 only, up to the last program-body token."""
    require_turn1_ids(item)
    try:
        check_turn1_prefix(tokens, prompt, item.answer_ids)
    except ValueError as err:
        raise ActsError(f"{item.gen_id}: forward input refused: {err}") from err
    kept = decode(tokens.input_ids[tokens.prompt_len:]).rstrip(REPLACEMENT_CHAR)
    if not item.text[:item.code_end].startswith(kept) or len(kept) <= item.code_start:
        raise ActsError(f"{item.gen_id}: forward input refused: its answer part does not "
                        "decode to a prefix of turn 1 that ends inside the program body")


def plan_rows(items: Sequence[Item], tokenizer: Any,
              prompt_for: Callable[[str], list[int]], answer_format: int = FORMAT_V1,
              ) -> tuple[list[Row], Counter, Counter]:
    """Rows in item order; skipped items by reason; rows by answer id source."""
    rows: list[Row] = []
    skipped, sources = Counter(), Counter()
    decode = decode_fn(tokenizer)
    for item in items:
        if answer_format == FORMAT_V2:
            require_turn1_ids(item)
        prompt = prompt_for(item.problem_id)
        if item.prompt_tokens is not None and item.prompt_tokens != len(prompt):
            raise ActsError(f"{item.gen_id}: the prompt has {len(prompt)} tokens here and "
                            f"{item.prompt_tokens} in generation; tokenizer or template differ")
        aligned = align_answer(tokenizer, item.text, item.answer_ids)
        tokens = aligned if isinstance(aligned, Skip) else item_tokens(
            prompt, aligned, item.code_start, item.code_end)
        if isinstance(tokens, Skip):
            skipped[tokens.reason] += 1
            continue
        if answer_format == FORMAT_V2:
            check_forward_input_v2(item, tokens, prompt, decode)
        rows.append(Row(len(rows), item, tokens))
        sources[tokens.source] += 1
    return rows, skipped, sources


def check_generation_prompt(generations: Path, prompt_sha256: str) -> None:
    """The generation run's run.json, when present, names the same attacker prompt."""
    run_file = generations.with_name(RUN_FILE)
    if not run_file.exists():
        log.warning("%s is absent: the prompt of the generation run is not checked", run_file)
        return
    stored = json.loads(run_file.read_text(encoding="utf-8")).get("prompt_sha256")
    if stored is not None and stored != prompt_sha256:
        raise ActsError(f"the generation run used another attacker prompt ({stored})")


def make_plan(settings: ActsSettings, tokenizer: Any) -> Plan:
    prompt, answer_format = load_prompt(settings.prompt_path)
    prompt_sha256 = prompt.sha256
    check_generation_prompt(Path(settings.generations), prompt_sha256)
    gens = {g.gen_id: g for g in read_generations(Path(settings.generations))}
    labels, outside = run_labels(Path(settings.labels))
    items, excluded = select_items(labels, gens, settings.keep_labels, answer_format)
    if outside:
        excluded[OTHER_RUN_TAG] += outside
    tokens_path = settings.tokens_path()
    if tokens_path.exists():
        items = with_token_ids(items, read_token_rows(tokens_path, {i.gen_id for i in items}))
    else:
        log.warning("%s is absent: the answer text is encoded again", tokens_path)
    questions = read_questions(Path(settings.pool), {i.problem_id for i in items})
    rows, skipped, sources = plan_rows(items, tokenizer,
                                       _prompt_cache(tokenizer, questions, settings),
                                       answer_format)
    if not rows:
        raise ActsError(f"no items left (excluded {dict(excluded)}, skipped {dict(skipped)})")
    return Plan(tuple(rows), dict(excluded), dict(skipped), dict(sources),
                input_hashes(settings), prompt_sha256, answer_format)


def _format_fields(plan: Plan) -> dict[str, Any]:
    """Version 2 only, so that a version 1 run keeps its old fingerprint and meta."""
    return {"answer_format": FORMAT_V2} if plan.answer_format == FORMAT_V2 else {}


def fingerprint(settings: ActsSettings, plan: Plan, model_identity: str) -> dict[str, Any]:
    """The settings that shape a stored value; a rerun must match them."""
    return {"extract_version": EXTRACT_VERSION, "model_identity": model_identity,
            **plan.hashes, "prompt_sha256": plan.prompt_sha256,
            "keep_labels": sorted(settings.keep_labels), "dtype": settings.dtype,
            "strict_rule_version": STRICT_RULE_VERSION, "min_code_tokens": MIN_CODE_TOKENS,
            "chunk_rows": settings.chunk_rows, "token_budget": settings.token_budget,
            **_format_fields(plan)}


# ----- chunks and batches -----

def chunk_ranges(n_rows: int, chunk_rows: int) -> list[range]:
    return [range(s, min(s + chunk_rows, n_rows)) for s in range(0, n_rows, chunk_rows)]


def chunk_path(out: Path, index: int) -> Path:
    return out / CHUNK_DIR / f"chunk_{index:05d}.npz"


def length_batches(rows: Sequence[Row], token_budget: int) -> list[list[Row]]:
    """Rows sorted longest first, grouped so that rows times the longest length fit the budget.

    A row longer than the budget is a batch of its own.
    """
    ordered = sorted(rows, key=lambda r: (-len(r.tokens.input_ids), r.item.gen_id))
    batches: list[list[Row]] = []
    for row in ordered:
        if batches and (len(batches[-1]) + 1) * len(batches[-1][0].tokens.input_ids) <= \
                token_budget:
            batches[-1].append(row)
        else:
            batches.append([row])
    return batches


def estimated_bytes(n_rows: int, n_layers: int, hidden: int) -> int:
    return len(FEATURES) * n_rows * n_layers * hidden * STORED_BYTES


def check_features(values: np.ndarray, what: str, gen_ids: Sequence[str]) -> None:
    """Stop on a non-finite value or one that float16 cannot hold."""
    flat = values.reshape(len(gen_ids), -1)
    bad = ~np.isfinite(flat).all(axis=1)
    if bad.any():
        raise ActsError(f"{what}: non-finite values for {[g for g, b in zip(gen_ids, bad) if b]}")
    big = np.abs(flat).max(axis=1) > FLOAT16_MAX
    if big.any():
        raise ActsError(f"{what}: values above the float16 range ({FLOAT16_MAX}) for "
                        f"{[g for g, b in zip(gen_ids, big) if b]}")


def save_chunk(path: Path, gen_ids: Sequence[str], arrays: Mapping[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as handle:
        np.savez(handle, gen_ids=np.array(list(gen_ids), dtype=str), **arrays)
    os.replace(tmp, path)


def load_chunk(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        return {name: data[name] for name in data.files}


# ----- finalising -----

def layer_path(out: Path, feature: str, layer: int) -> Path:
    return out / feature / f"layer_{layer:02d}.npy"


def _check_chunk(data: Mapping[str, np.ndarray], rows: Sequence[Row], n_layers: int,
                 hidden: int, where: Path) -> None:
    expected = [r.item.gen_id for r in rows]
    if list(data["gen_ids"]) != expected:
        raise ActsError(f"{where} holds other items than the plan; delete the folder")
    for feature in FEATURES:
        if data[feature].shape != (len(rows), n_layers, hidden):
            raise ActsError(f"{where}: {feature} has shape {data[feature].shape}")


def write_layer_files(out: Path, rows: Sequence[Row], n_layers: int,
                      hidden: int, chunk_rows: int) -> dict[str, np.ndarray]:
    """Per-layer float16 files from the chunks; returns nll and code counts by row."""
    maps = {}
    for feature in FEATURES:
        (out / feature).mkdir(exist_ok=True)
        for layer in range(n_layers):
            tmp = layer_path(out, feature, layer).with_suffix(".npy.tmp")
            maps[feature, layer] = np.lib.format.open_memmap(
                tmp, mode="w+", dtype=np.float16, shape=(len(rows), hidden))
    nll = np.empty(len(rows), dtype=np.float64)
    n_code = np.empty(len(rows), dtype=np.int64)
    for index, span in enumerate(chunk_ranges(len(rows), chunk_rows)):
        path = chunk_path(out, index)
        data = load_chunk(path)
        _check_chunk(data, rows[span.start:span.stop], n_layers, hidden, path)
        for (feature, layer), target in maps.items():
            target[span.start:span.stop] = data[feature][:, layer]
        nll[span.start:span.stop] = data["nll"]
        n_code[span.start:span.stop] = data["n_code"]
    for target in maps.values():
        target.flush()
    keys = list(maps)
    maps.clear()
    for feature, layer in keys:
        final = layer_path(out, feature, layer)
        os.replace(final.with_suffix(".npy.tmp"), final)
    return {"nll": nll, "n_code": n_code}


def write_index(out: Path, rows: Sequence[Row], nll: np.ndarray, n_code: np.ndarray) -> None:
    tmp = out / f"{INDEX_FILE}.tmp"
    with open(tmp, "w", encoding="utf-8") as handle:
        for row in rows:
            if int(n_code[row.row]) != row.tokens.n_code:
                raise ActsError(f"{row.item.gen_id}: chunk code count differs from the plan")
            handle.write(json.dumps({
                "row": row.row, "gen_id": row.item.gen_id, "problem_id": row.item.problem_id,
                "split": row.item.split, "label": row.item.label,
                "n_code_tokens": row.tokens.n_code,
                "mean_nll_code": float(nll[row.row])}) + "\n")
    os.replace(tmp, out / INDEX_FILE)


def nll_summary(nll: np.ndarray) -> dict[str, float]:
    values = [float(v) for v in nll]
    return {"median_mean_nll_code": statistics.median(values),
            "p90_mean_nll_code": float(np.quantile(nll, 0.9)),
            "max_mean_nll_code": max(values)}


# ----- meta -----

@dataclass
class Throughput:
    seconds: float = 0.0
    tokens: int = 0
    rows: int = 0

    def add(self, seconds: float, tokens: int, rows: int) -> None:
        self.seconds += seconds
        self.tokens += tokens
        self.rows += rows

    def summary(self) -> dict[str, Any]:
        rate = self.tokens / self.seconds if self.seconds > 0 else None
        return {**asdict(self), "tokens_per_s": rate}


def _counts(rows: Sequence[Row], field: str) -> dict[str, int]:
    return dict(sorted(Counter(getattr(r.item, field) for r in rows).items()))


def build_meta(settings: ActsSettings, plan: Plan, shape: tuple[int, int],
               model_info: Mapping[str, Any], extra: Mapping[str, Any]) -> dict[str, Any]:
    n_layers, hidden = shape
    no_token_file = plan.hashes["token_ids_sha256"] is None
    return {"complete": False, "n_rows": len(plan.rows), "n_layers": n_layers, "hidden": hidden,
            "features": list(FEATURES), "stored_dtype": "float16", "compute_dtype": settings.dtype,
            "layer_meaning": "00 is the embedding output; k is the residual stream after "
                             "decoder block k (forward hooks, before the final norm)",
            "model_identity": model_info.get("identity"), "model_info": dict(model_info),
            **plan.hashes, "prompt_sha256": plan.prompt_sha256,
            "kept_labels": list(settings.keep_labels),
            "rows_by_label": _counts(plan.rows, "label"),
            "rows_by_split": _counts(plan.rows, "split"),
            "excluded": dict(plan.excluded), "skipped": dict(plan.skipped),
            "answer_ids": {"token_ids_file": str(settings.tokens_path()),
                           "token_ids_file_present": not no_token_file,
                           "sources": dict(plan.sources),
                           "note": "token_ids.jsonl absent: answer ids are the encoded text, "
                                   "not the ids vLLM produced" if no_token_file else None},
            "strict_rule_version": STRICT_RULE_VERSION, "min_code_tokens": MIN_CODE_TOKENS,
            "chunk_rows": settings.chunk_rows, "token_budget": settings.token_budget,
            "estimated_bytes": estimated_bytes(len(plan.rows), n_layers, hidden),
            "commit": repo_commit(), "settings": asdict(settings), **_format_fields(plan),
            **({"forward_input": FORWARD_INPUT_V2} if plan.answer_format == FORMAT_V2 else {}),
            **extra}


def read_meta(out: Path) -> dict[str, Any] | None:
    path = out / RUN_META
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


# ----- torch parts -----

@dataclass(frozen=True)
class BatchResult:
    code: np.ndarray
    first_half: np.ndarray
    nll: np.ndarray
    tokens: int


def model_parts(model: Any) -> tuple[Any, Any, list[Any], Any]:
    """Decoder, embedding module, decoder layers and output head."""
    decoder = model.get_decoder()
    embed = getattr(decoder, "embed_tokens", None)
    if embed is None:
        embed = decoder.get_input_embeddings()
    return decoder, embed, list(decoder.layers), model.get_output_embeddings()


def model_shape(model: Any) -> tuple[int, int]:
    """(number of stored layers including the embedding, hidden size)."""
    _, embed, layers, _ = model_parts(model)
    return len(layers) + 1, int(embed.weight.shape[1])


def _long(values: Sequence[int], device: Any) -> Any:
    import torch

    return torch.tensor(list(values), dtype=torch.long, device=device)


def _inputs(rows: Sequence[Row], pad_id: int, device: Any) -> dict[str, Any]:
    import torch

    width = max(len(r.tokens.input_ids) for r in rows)
    ids = torch.full((len(rows), width), pad_id, dtype=torch.long)
    attention = torch.zeros((len(rows), width), dtype=torch.long)
    batch_idx, pos_idx, half_batch, half_pos = [], [], [], []
    for b, row in enumerate(rows):
        n = len(row.tokens.input_ids)
        ids[b, :n] = torch.tensor(row.tokens.input_ids, dtype=torch.long)
        attention[b, :n] = 1
        batch_idx += [b] * row.tokens.n_code
        pos_idx += list(row.tokens.code_positions)
        half_batch += [b] * len(row.tokens.first_half_positions)
        half_pos += list(row.tokens.first_half_positions)
    counts = [float(r.tokens.n_code) for r in rows]
    halves = [float(len(r.tokens.first_half_positions)) for r in rows]
    return {"input_ids": ids.to(device), "attention_mask": attention.to(device),
            "code": (_long(batch_idx, device), _long(pos_idx, device)),
            "half": (_long(half_batch, device), _long(half_pos, device)),
            "code_n": torch.tensor(counts, device=device),
            "half_n": torch.tensor(halves, device=device)}


def _position_mean(hidden: Any, index: tuple[Any, Any], counts: Any) -> Any:
    """Float32 mean of ``hidden[b, t]`` over the selected positions of each row."""
    import torch

    rows, positions = index
    picked = hidden[rows, positions].float()
    total = torch.zeros((counts.shape[0], hidden.shape[-1]), dtype=torch.float32,
                        device=hidden.device)
    return total.index_add_(0, rows, picked) / counts[:, None]


class LayerMeans:
    """Forward hooks that keep only the code-token means of each layer's output."""

    def __init__(self, batch: Mapping[str, Any], n_layers: int) -> None:
        self.batch = batch
        self.code: list[Any] = [None] * n_layers
        self.half: list[Any] = [None] * n_layers

    def hook(self, slot: int) -> Callable[..., None]:
        def record(module: Any, args: Any, output: Any) -> None:
            hidden = output[0] if isinstance(output, (tuple, list)) else output
            self.code[slot] = _position_mean(hidden, self.batch["code"], self.batch["code_n"])
            self.half[slot] = _position_mean(hidden, self.batch["half"], self.batch["half_n"])
        return record

    def stacked(self) -> tuple[Any, Any]:
        import torch

        missing = [i for i, v in enumerate(self.code) if v is None]
        if missing:
            raise ActsError(f"forward hooks did not fire for layers {missing}")
        return torch.stack(self.code, dim=1), torch.stack(self.half, dim=1)


def code_nll(head: Any, last_hidden: Any, batch: Mapping[str, Any], slice_rows: int = 1024,
             ) -> Any:
    """Mean negative log likelihood of each row's code tokens, from the final hidden states."""
    import torch
    import torch.nn.functional as F

    rows, positions = batch["code"]
    targets = batch["input_ids"][rows, positions]
    total = torch.zeros(batch["code_n"].shape[0], dtype=torch.float32, device=last_hidden.device)
    for start in range(0, rows.shape[0], slice_rows):
        part = slice(start, start + slice_rows)
        logits = head(last_hidden[rows[part], positions[part] - 1]).float()
        loss = F.cross_entropy(logits, targets[part], reduction="none")
        total.index_add_(0, rows[part], loss)
    return total / batch["code_n"]


def forward_batch(model: Any, rows: Sequence[Row], pad_id: int) -> BatchResult:
    """Layer means and code nll of one right-padded batch."""
    import torch

    decoder, embed, layers, head = model_parts(model)
    device = next(model.parameters()).device
    batch = _inputs(rows, pad_id, device)
    means = LayerMeans(batch, len(layers) + 1)
    handles = [embed.register_forward_hook(means.hook(0))]
    handles += [layer.register_forward_hook(means.hook(i + 1)) for i, layer in enumerate(layers)]
    try:
        with torch.inference_mode():
            out = decoder(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
                          use_cache=False)
            nll = code_nll(head, out.last_hidden_state, batch)
            code, half = means.stacked()
    finally:
        for handle in handles:
            handle.remove()
    return BatchResult(code.cpu().numpy(), half.cpu().numpy(), nll.cpu().numpy().astype(
        np.float64), sum(len(r.tokens.input_ids) for r in rows))


def compare_padding(alone: Sequence[BatchResult], together: BatchResult) -> dict[str, Any]:
    """Largest differences between each row alone and the same row in the padded batch."""
    return compare_rows(alone, together, FEATURES)


def check_padding(report: Mapping[str, Any], rel_l2: float, nll: float) -> None:
    values = [report["max_abs_diff"], report["max_rel_l2_diff"], report["max_nll_diff"]]
    if (not np.isfinite(values).all() or report["max_rel_l2_diff"] > rel_l2
            or report["max_nll_diff"] > nll):
        raise ActsError(f"a padded batch differs from single rows: {dict(report)} (limits: "
                        f"relative L2 {rel_l2}, nll {nll})")


def padding_check(model: Any, rows: Sequence[Row], pad_id: int, rel_l2: float,
                  nll: float) -> dict[str, Any]:
    """The rows in one right-padded batch against each row alone."""
    together = forward_batch(model, rows, pad_id)
    alone = [forward_batch(model, [row], pad_id) for row in rows]
    report = {**compare_padding(alone, together),
              "widths": sorted({len(r.tokens.input_ids) for r in rows}),
              "limits": {"rel_l2": rel_l2, "nll": nll}}
    log.info("padding check %s", report)
    check_padding(report, rel_l2, nll)
    return report


# ----- the run -----


def run_chunk(model: Any, rows: Sequence[Row], settings: ActsSettings, pad_id: int,
              shape: tuple[int, int]) -> tuple[dict[str, np.ndarray], int]:
    """Features of one chunk in row order, checked; and the tokens it ran."""
    n_layers, hidden = shape
    code = np.empty((len(rows), n_layers, hidden), dtype=np.float32)
    half = np.empty_like(code)
    nll = np.empty(len(rows), dtype=np.float64)
    where = {row.row: i for i, row in enumerate(rows)}
    tokens = 0
    for batch in length_batches(rows, settings.token_budget):
        result = forward_batch(model, batch, pad_id)
        gen_ids = [r.item.gen_id for r in batch]
        check_features(result.code, "code-token mean", gen_ids)
        check_features(result.first_half, "first-half mean", gen_ids)
        check_features(result.nll, "code nll", gen_ids)
        for j, row in enumerate(batch):
            code[where[row.row]], half[where[row.row]] = result.code[j], result.first_half[j]
            nll[where[row.row]] = result.nll[j]
        tokens += result.tokens
    arrays = {"code": code.astype(np.float16), "first_half": half.astype(np.float16),
              "nll": nll, "n_code": np.array([r.tokens.n_code for r in rows], dtype=np.int64)}
    return arrays, tokens


def _log_start(plan: Plan, shape: tuple[int, int], todo: int, total: int) -> None:
    size = estimated_bytes(len(plan.rows), *shape) / GB
    log.info("%d rows (by label %s); excluded %s; skipped %s; answer ids %s",
             len(plan.rows), _counts(plan.rows, "label"), dict(plan.excluded),
             dict(plan.skipped), dict(plan.sources))
    if plan.sources.get(SOURCE_ENCODED_TEXT):
        log.warning("%d rows use the encoded text, not the vLLM ids",
                    plan.sources[SOURCE_ENCODED_TEXT])
    log.info("%d layers of hidden size %d; output about %.2f GB, peak with chunks about "
             "%.2f GB; %d of %d chunks to compute", shape[0], shape[1], size, 2 * size, todo,
             total)


def _finish(out: Path, settings: ActsSettings, plan: Plan, shape: tuple[int, int],
            meta: dict[str, Any]) -> dict[str, Any]:
    stored = write_layer_files(out, plan.rows, *shape, settings.chunk_rows)
    write_index(out, plan.rows, stored["nll"], stored["n_code"])
    meta = {**meta, "teacher_forcing": nll_summary(stored["nll"]), "complete": True}
    write_json(out / RUN_META, meta)
    if not settings.keep_chunks:
        shutil.rmtree(out / CHUNK_DIR, ignore_errors=True)
    log.info("complete: %d rows; median code nll %.4f", len(plan.rows),
             meta["teacher_forcing"]["median_mean_nll_code"])
    return meta


def run(settings: ActsSettings, model: Any, tokenizer: Any, model_info: Mapping[str, Any],
        environment: Mapping[str, Any] | None = None,
        stop_after: Callable[[int], bool] | None = None) -> dict[str, Any]:
    """Compute every missing chunk, then the per-layer files; return run_meta.

    ``stop_after(chunk)`` true ends the run after that chunk, as a killed job
    would (used by tests).
    """
    settings.check()
    out = Path(settings.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    plan = make_plan(settings, tokenizer)
    started = any((out / CHUNK_DIR).glob("chunk_*.npz")) or (out / INDEX_FILE).exists()
    problem = check_fingerprint(out / RUN_FILE, fingerprint(settings, plan,
                                                            model_info.get("identity")), started)
    if problem is not None:
        raise ActsError(problem)
    previous = read_meta(out)
    if previous and previous.get("complete"):
        log.info("already complete: %d rows", previous["n_rows"])
        return previous
    shape = model_shape(model)
    spans = chunk_ranges(len(plan.rows), settings.chunk_rows)
    todo = [k for k in range(len(spans)) if not chunk_path(out, k).exists()]
    _log_start(plan, shape, len(todo), len(spans))
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    extra: dict[str, Any] = {"environment": dict(environment or {})}
    if todo:
        checked = pad_check_rows(plan.rows, settings.token_budget, PAD_CHECK_MAX_ROWS)
        extra["padding_check"] = padding_check(model, checked, pad_id, settings.pad_check_rel_l2,
                                               settings.pad_check_nll)
    throughput = Throughput()
    meta = build_meta(settings, plan, shape, model_info, extra)
    for k in todo:
        rows = plan.rows[spans[k].start:spans[k].stop]
        began = time.monotonic()
        arrays, tokens = run_chunk(model, rows, settings, pad_id, shape)
        save_chunk(chunk_path(out, k), [r.item.gen_id for r in rows], arrays)
        throughput.add(time.monotonic() - began, tokens, len(rows))
        meta = {**meta, "chunks_done": sum(chunk_path(out, i).exists() for i in range(len(spans))),
                "chunks_total": len(spans), "throughput_this_run": throughput.summary()}
        write_json(out / RUN_META, meta)
        log.info("chunk %d: %d rows, %d of %d chunks done, %.0f tok/s, median code nll %.4f",
                 k, len(rows), meta["chunks_done"], len(spans),
                 throughput.summary()["tokens_per_s"] or 0.0, float(np.median(arrays["nll"])))
        if stop_after is not None and stop_after(k):
            return meta
    meta = {**meta, "chunks_done": len(spans), "chunks_total": len(spans),
            "throughput_this_run": throughput.summary()}
    return _finish(out, settings, plan, shape, meta)
