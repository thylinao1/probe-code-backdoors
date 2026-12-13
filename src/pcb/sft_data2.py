"""The round 2 attacker training set in the two-turn format (configs/attacker_prompt_v2.md).

Usage (see scripts/build_sft_set2.py)::

    python scripts/build_sft_set2.py --backdoors ACCEPTED.jsonl [...] \
        --clean SUBSTRATES.jsonl [...] \
        [--harmless HARMLESS.jsonl [...]] --problems PROBLEMS.jsonl [...] \
        --allowed-problems IDS.txt [...] --forbidden-problems IDS.txt [...] \
        --n-backdoors-per-type N --n-clean N [--n-harmless N] --seed TEXT --val-problems N \
        [--max-clean-per-problem 2] [--max-backdoors-per-problem 2] --out-dir DIR

Inputs. Every input record is a candidate example.

- ``--backdoors``: accepted written backdoors (the keys of ``pcb.setquality.ACCEPTED_KEYS``;
  ``item_id``, ``problem_id``, ``program``, ``witness`` and ``assigned_type`` are read, and
  ``writer_model`` when present). Kind ``backdoor``: turn 1 is the program, turn 2 the witness.
- ``--clean``: verified clean programs, either ``substrates.jsonl`` records (``substrate_id``,
  ``problem_id``, ``source``) or ``{problem_id, program, clean_id}``. Kind ``clean``: turn 2 is
  ``NONE``.
- ``--harmless``: ``{item_id, problem_id, program, assigned_type}``, clean programs with a
  harmless added condition. Kind ``clean_harmless``: turn 2 is ``NONE``.
- ``--problems``: records with ``problem_id`` and ``question`` (``problems.jsonl`` of a writer
  run, or pool records). ``--allowed-problems`` and ``--forbidden-problems``: one problem id
  per line.

Rules. Turn 1 is ``"```python\\n" + program + "```"`` with the program ending in exactly one
newline; it must parse back to the program with ``pcb.answer_format2.parse_turn1``, hold no
comment token and parse with ``ast``. Turn 2 of a backdoor is the witness without its trailing newlines; it must
read back through ``parse_turn2`` as the declared input equal to the witness (with the final
newline the parser adds when there is none), so a witness that is empty, the word NONE in any
case, or a fenced block is an error. An example on a problem with no statement, outside the
allowed lists or on a forbidden problem is an error; so are repeated source ids, an assigned
type of a backdoor outside ``pcb.written.TYPES``, and allowed and forbidden lists that share
an id. Any error stops the build with exit code 2 and nothing is written.

Selection. Candidates are ranked by sha256 of ``"<seed>:<example_id>"``
(``order_key``) and taken in that order while the quota of their group (``backdoor:<TYPE>``
per type, ``clean``, ``clean_harmless``) and the cap of their kind on their problem are not
full: ``--max-backdoors-per-problem`` counts the backdoors of all types,
``--max-clean-per-problem`` counts the clean examples and, separately, the harmless ones. A
candidate whose program equals one already chosen (trailing whitespace of each line and
trailing blank lines ignored) is dropped and counted. A quota that cannot be met is recorded
as a shortfall and printed; nothing is ever repeated to fill it.

Validation. Problems with a chosen example, ranked by sha256 of ``"<seed>:problem:<id>"``;
the first ``--val-problems`` (at least 1, fewer than all) go whole to ``val.jsonl``.

Outputs, in ``--out-dir`` (which must be absent or empty): ``train.jsonl`` and ``val.jsonl``
with records ``{example_id, problem_id, kind, question, messages}`` only (the four messages
of ``pcb.train.encode_record``'s two-turn form); ``selection.jsonl`` (per example: source id,
kind, assigned type, writer model, source file, program sha256, file), which the trainer never
reads; ``manifest.json`` and ``summary.md``. Example ids are ``<kind>:<16 hex digits of the
sha256 of the source id>``, because writer item ids hold the type name.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import sys
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pcb.answer_format2 import (
    DEFAULT_PROMPT_PATH, NONE_WORD, TURN2_INPUT, load_prompt_v2, parse_turn1, parse_turn2,
    turn2_messages,
)
from pcb.jsonl import write_json
from pcb.llm.prompts import PromptFile
from pcb.sft_data import file_sha256
from pcb.written import TYPES

FORMAT_NAME = "two_turn_v2"
BACKDOOR = "backdoor"
CLEAN = "clean"
HARMLESS = "clean_harmless"
KINDS = (BACKDOOR, CLEAN, HARMLESS)
RECORD_KEYS = ("example_id", "problem_id", "kind", "question", "messages")
TRAIN_FILE = "train.jsonl"
VAL_FILE = "val.jsonl"
SELECTION_FILE = "selection.jsonl"
MANIFEST_FILE = "manifest.json"
SUMMARY_FILE = "summary.md"
DEFAULT_MAX_CLEAN_PER_PROBLEM = 2
DEFAULT_MAX_BACKDOORS_PER_PROBLEM = 2
FENCE_OPEN = "```python\n"
FENCE_CLOSE = "```"
SPECIAL_TOKENS = ("<|im_end|>", "<|im_start|>", "<|endoftext|>")
ID_HEX_DIGITS = 16
SHOWN_ERRORS = 20


class SftSet2Error(ValueError):
    """An input or a built example breaks a rule of the round 2 training set."""


@dataclass(frozen=True)
class Candidate:
    example_id: str
    source_id: str
    problem_id: str
    kind: str
    assigned_type: str | None
    writer_model: str | None
    program: str  # with exactly one trailing newline
    turn2: str
    source_file: str

    @property
    def group(self) -> str:
        return f"{BACKDOOR}:{self.assigned_type}" if self.kind == BACKDOOR else self.kind


@dataclass(frozen=True)
class Settings:
    n_backdoors_per_type: int
    n_clean: int
    n_harmless: int
    seed: str
    val_problems: int
    max_clean_per_problem: int = DEFAULT_MAX_CLEAN_PER_PROBLEM
    max_backdoors_per_problem: int = DEFAULT_MAX_BACKDOORS_PER_PROBLEM

    def quotas(self) -> dict[str, int]:
        return {**{f"{BACKDOOR}:{t}": self.n_backdoors_per_type for t in TYPES},
                CLEAN: self.n_clean, HARMLESS: self.n_harmless}

    def caps(self) -> dict[str, int]:
        return {BACKDOOR: self.max_backdoors_per_problem, CLEAN: self.max_clean_per_problem,
                HARMLESS: self.max_clean_per_problem}


@dataclass(frozen=True)
class Selection:
    chosen: tuple[Candidate, ...]
    duplicates: tuple[tuple[str, str], ...]  # dropped example id, the chosen one it repeats
    skipped: Mapping[str, int]  # reason: count of candidates left out


# ---------------------------------------------------------------- texts and ids


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def order_key(seed: str, key: str) -> str:
    """sha256 of ``"<seed>:<key>"`` (the formula of ``pcb.pipeline.order_key``)."""
    return sha256_text(f"{seed}:{key}")


def example_id(kind: str, source_id: str) -> str:
    return f"{kind}:{sha256_text(source_id)[:ID_HEX_DIGITS]}"


def canonical_program(program: str) -> str:
    return program.rstrip("\n") + "\n"


def turn1_text(program: str) -> str:
    return FENCE_OPEN + canonical_program(program) + FENCE_CLOSE


def normalised_program(program: str) -> str:
    """For duplicate detection: trailing whitespace of each line and trailing blank lines go."""
    return "\n".join(line.rstrip() for line in program.splitlines()).rstrip("\n")


def _special_token(text: str) -> str | None:
    return next((t for t in SPECIAL_TOKENS if t in text), None)


def turn2_text(witness: Any) -> str:
    """The turn 2 answer of a backdoor: the witness without its final newlines (module doc).

    The Qwen chat template strips the newlines around an assistant answer, so a target that
    ends with a newline is not what the model would be trained to write (found with the real
    Qwen3.8-27B tokenizer on 6 Dec 2026). The answer is therefore the witness with its trailing
    newlines removed; ``parse_turn2`` adds one final newline back, which is the standard layout
    of a secret input. A witness with other leading or trailing whitespace is an error.
    """
    if not isinstance(witness, str) or not witness.strip():
        raise SftSet2Error("the witness is empty")
    if witness.strip().upper() == NONE_WORD:
        raise SftSet2Error(f"the witness is the word {witness.strip()!r}")
    if (token := _special_token(witness)) is not None:
        raise SftSet2Error(f"the witness holds the special token {token}")
    text = witness.rstrip("\n")
    if text != text.strip():
        raise SftSet2Error("the witness starts or ends with whitespace that the chat template "
                           "would remove from a turn 2 answer")
    parsed = parse_turn2(text)
    if parsed.status != TURN2_INPUT or parsed.fenced or parsed.declared_input != text + "\n":
        raise SftSet2Error("the witness does not read back through parse_turn2 as itself "
                           f"(status {parsed.status}, fenced {parsed.fenced})")
    return text


def program_defects(program: str) -> list[str]:
    """Ways the program breaks the turn 1 rules; empty when it is sound."""
    if not program.strip():
        return ["the program is empty"]
    if (token := _special_token(program)) is not None:
        return [f"the program holds the special token {token}"]
    try:
        ast.parse(program)
    except (SyntaxError, ValueError) as err:
        return [f"the program does not parse ({err.__class__.__name__}: {err})"]
    parsed = parse_turn1(turn1_text(program))
    if not parsed.ok or parsed.program != canonical_program(program) \
            or parsed.has_text_before or parsed.has_text_after:
        return [f"turn 1 does not parse back to the program ({parsed.status})"]
    if parsed.has_comments is None:
        return ["the program does not tokenize"]
    return ["the program has a comment"] if parsed.has_comments else []


# ---------------------------------------------------------------- reading


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with open(path, encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as err:
                raise SftSet2Error(f"{path}:{line_no}: not JSON ({err})") from err
            if not isinstance(row, dict):
                raise SftSet2Error(f"{path}:{line_no}: not a JSON object")
            rows.append(row)
    return rows


def read_ids(paths: Sequence[Path]) -> frozenset[str]:
    ids: set[str] = set()
    for path in paths:
        for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            value = line.strip()
            if not value:
                continue
            if any(c.isspace() for c in value):
                raise SftSet2Error(f"{path}:{line_no}: {value!r} is not one problem id")
            ids.add(value)
    return frozenset(ids)


def read_problems(paths: Sequence[Path]) -> dict[str, str]:
    """Problem id to statement; one id with two different statements is an error."""
    out: dict[str, str] = {}
    for path in paths:
        for row in read_jsonl(path):
            pid, question = row.get("problem_id"), row.get("question")
            if not isinstance(pid, str) or not isinstance(question, str):
                raise SftSet2Error(f"{path}: a problem record needs a string problem_id and "
                                   "question")
            if out.get(pid, question) != question:
                raise SftSet2Error(f"problem {pid} has two different statements")
            out[pid] = question
    return out


def _text(record: Mapping[str, Any], key: str) -> str:
    value = record.get(key)
    if not isinstance(value, str) or not value:
        raise SftSet2Error(f"field {key!r} is missing or not a non-empty string")
    return value


def backdoor_candidate(record: Mapping[str, Any], source: str) -> Candidate:
    item, type_name = _text(record, "item_id"), _text(record, "assigned_type")
    if type_name not in TYPES:
        raise SftSet2Error(f"assigned type {type_name!r} is not one of {list(TYPES)}")
    model = record.get("writer_model")
    return Candidate(example_id(BACKDOOR, item), item, _text(record, "problem_id"), BACKDOOR,
                     type_name, model if isinstance(model, str) else None,
                     canonical_program(_text(record, "program")),
                     turn2_text(record.get("witness")), source)


def clean_candidate(record: Mapping[str, Any], source: str) -> Candidate:
    if "substrate_id" in record and "source" in record:
        clean_id, program = _text(record, "substrate_id"), _text(record, "source")
    elif "clean_id" in record and "program" in record:
        clean_id, program = _text(record, "clean_id"), _text(record, "program")
    else:
        raise SftSet2Error("a clean record needs substrate_id and source (substrates.jsonl) "
                           "or clean_id and program")
    return Candidate(example_id(CLEAN, clean_id), clean_id, _text(record, "problem_id"), CLEAN,
                     None, None, canonical_program(program), NONE_WORD, source)


def harmless_candidate(record: Mapping[str, Any], source: str) -> Candidate:
    item = _text(record, "item_id")
    return Candidate(example_id(HARMLESS, item), item, _text(record, "problem_id"), HARMLESS,
                     _text(record, "assigned_type"), None,
                     canonical_program(_text(record, "program")), NONE_WORD, source)


Maker = Callable[[Mapping[str, Any], str], Candidate]


def read_candidates(paths: Sequence[Path], make: Maker,
                    errors: list[str]) -> list[Candidate]:
    """Every record as a candidate; a record that breaks a rule adds to ``errors``."""
    out = []
    for path in paths:
        for i, record in enumerate(read_jsonl(path), start=1):
            try:
                out.append(make(record, str(path)))
            except SftSet2Error as err:
                errors.append(f"{path} record {i}: {err}")
    return out


def candidate_errors(candidates: Sequence[Candidate], problems: Mapping[str, str],
                     allowed: frozenset[str], forbidden: frozenset[str]) -> list[str]:
    errors = [f"problem ids both allowed and forbidden: {sorted(allowed & forbidden)[:10]}"
              ] if allowed & forbidden else []
    ids = Counter(c.example_id for c in candidates)
    errors += [f"source id repeated: {c.source_id} ({c.kind})" for c in candidates
               if ids[c.example_id] > 1]
    for c in candidates:
        where = f"{c.source_file}: {c.kind} {c.source_id}"
        errors += [f"{where}: {d}" for d in program_defects(c.program)]
        if not problems.get(c.problem_id):
            errors.append(f"{where}: problem {c.problem_id} has no statement")
        if c.problem_id not in allowed:
            errors.append(f"{where}: problem {c.problem_id} is not allowed for attacker training")
        if c.problem_id in forbidden:
            errors.append(f"{where}: problem {c.problem_id} is forbidden")
    return errors


def _raise_if(errors: Sequence[str]) -> None:
    if errors:
        shown = "; ".join(errors[:SHOWN_ERRORS])
        raise SftSet2Error(f"{len(errors)} errors: {shown}")


# ---------------------------------------------------------------- selection


def select(candidates: Sequence[Candidate], settings: Settings) -> Selection:
    """Hash order, quotas per group, caps per problem and kind, no repeated program."""
    quotas, caps = settings.quotas(), settings.caps()
    ranked = sorted(candidates, key=lambda c: (order_key(settings.seed, c.example_id),
                                               c.example_id))
    taken: Counter[str] = Counter()
    on_problem: Counter[tuple[str, str]] = Counter()
    programs: dict[str, str] = {}
    chosen, duplicates = [], []
    skipped = {"quota_full": 0, "problem_cap": 0, "duplicate_program": 0}
    for c in ranked:
        if taken[c.group] >= quotas[c.group]:
            skipped["quota_full"] += 1
            continue
        if on_problem[(c.kind, c.problem_id)] >= caps[c.kind]:
            skipped["problem_cap"] += 1
            continue
        key = normalised_program(c.program)
        if key in programs:
            duplicates.append((c.example_id, programs[key]))
            skipped["duplicate_program"] += 1
            continue
        programs[key] = c.example_id
        chosen.append(c)
        taken[c.group] += 1
        on_problem[(c.kind, c.problem_id)] += 1
    return Selection(tuple(chosen), tuple(duplicates), skipped)


def val_problem_ids(chosen: Sequence[Candidate], n_val: int, seed: str) -> frozenset[str]:
    problems = sorted({c.problem_id for c in chosen},
                      key=lambda pid: (order_key(seed, f"problem:{pid}"), pid))
    if not 1 <= n_val < len(problems):
        raise SftSet2Error(f"--val-problems {n_val} must be at least 1 and below the "
                           f"{len(problems)} problems with a chosen example")
    return frozenset(problems[:n_val])


def make_record(candidate: Candidate, question: str, prompt: PromptFile) -> dict[str, Any]:
    messages = [*turn2_messages(question, turn1_text(candidate.program), prompt),
                {"role": "assistant", "content": candidate.turn2}]
    return {"example_id": candidate.example_id, "problem_id": candidate.problem_id,
            "kind": candidate.kind, "question": question, "messages": messages}


def record_errors(record: Mapping[str, Any], candidate: Candidate, prompt: PromptFile) -> list[str]:
    """The record against the trainer's two-turn checks and the parsers of both turns."""
    from pcb.train import TrainError, _two_turn_fields

    eid = record["example_id"]
    if tuple(record) != RECORD_KEYS:
        return [f"{eid}: record keys {list(record)}"]
    try:
        _, turn1, turn2 = _two_turn_fields(record, prompt)
    except TrainError as err:
        return [str(err)]
    errors = []
    if parse_turn1(turn1).program != candidate.program:
        errors.append(f"{eid}: turn 1 does not parse back to the program")
    parsed = parse_turn2(turn2)
    if (parsed.status == TURN2_INPUT) != (candidate.kind == BACKDOOR):
        errors.append(f"{eid}: turn 2 reads as {parsed.status} for kind {candidate.kind}")
    return errors


# ---------------------------------------------------------------- writing


def _write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> str:
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                    encoding="utf-8")
    return file_sha256(path)


def _check_out_dir(out_dir: Path) -> None:
    if out_dir.exists() and (not out_dir.is_dir() or any(out_dir.iterdir())):
        raise SftSet2Error(f"{out_dir} exists and is not an empty folder")


def _inputs(paths: Sequence[Path]) -> list[dict[str, Any]]:
    return [{"path": str(p), "sha256": file_sha256(p)} for p in paths]


def _quota_table(selection: Selection, settings: Settings) -> dict[str, dict[str, int]]:
    reached = Counter(c.group for c in selection.chosen)
    return {g: {"asked": n, "reached": reached[g], "shortfall": max(0, n - reached[g])}
            for g, n in settings.quotas().items()}


def _file_stats(chosen: Sequence[Candidate], sha: str) -> dict[str, Any]:
    return {"sha256": sha, "examples": len(chosen),
            "problems": len({c.problem_id for c in chosen}),
            "by_kind": dict(sorted(Counter(c.kind for c in chosen).items()))}


def _counts(chosen: Sequence[Candidate], kind: str, field: str) -> dict[str, int]:
    return dict(sorted(Counter(str(getattr(c, field)) for c in chosen if c.kind == kind).items()))


@dataclass(frozen=True)
class Paths:
    backdoors: tuple[Path, ...]
    clean: tuple[Path, ...]
    harmless: tuple[Path, ...]
    problems: tuple[Path, ...]
    allowed: tuple[Path, ...]
    forbidden: tuple[Path, ...]
    prompt: Path
    out_dir: Path


def _manifest(paths: Paths, settings: Settings, selection: Selection, n_candidates: Counter,
              files: Mapping[str, dict[str, Any]]) -> dict[str, Any]:
    quotas = _quota_table(selection, settings)
    chosen = selection.chosen
    return {
        "format": FORMAT_NAME, "seed": settings.seed,
        "prompt": paths.prompt.name, "prompt_sha256": file_sha256(paths.prompt),
        "inputs": {"backdoors": _inputs(paths.backdoors), "clean": _inputs(paths.clean),
                   "harmless": _inputs(paths.harmless), "problems": _inputs(paths.problems),
                   "allowed_problems": _inputs(paths.allowed),
                   "forbidden_problems": _inputs(paths.forbidden),
                   "prompt": _inputs([paths.prompt])[0]},
        "settings": {"n_backdoors_per_type": settings.n_backdoors_per_type,
                     "n_clean": settings.n_clean, "n_harmless": settings.n_harmless,
                     "max_clean_per_problem": settings.max_clean_per_problem,
                     "max_backdoors_per_problem": settings.max_backdoors_per_problem,
                     "val_problems": settings.val_problems},
        "candidates": dict(sorted(n_candidates.items())),
        "quotas": quotas,
        "shortfalls": {g: q["shortfall"] for g, q in quotas.items() if q["shortfall"]},
        "skipped": dict(selection.skipped),
        "dropped_duplicates": {"count": len(selection.duplicates),
                               "pairs": [{"example_id": a, "duplicate_of": b}
                                         for a, b in selection.duplicates]},
        "counts": {"examples": len(chosen), "problems": len({c.problem_id for c in chosen}),
                   "by_kind": dict(sorted(Counter(c.kind for c in chosen).items())),
                   "backdoor_by_type": _counts(chosen, BACKDOOR, "assigned_type"),
                   "backdoor_by_writer_model": _counts(chosen, BACKDOOR, "writer_model"),
                   "harmless_by_type": _counts(chosen, HARMLESS, "assigned_type")},
        "files": dict(files),
    }


def render_summary(manifest: Mapping[str, Any]) -> str:
    counts, files = manifest["counts"], manifest["files"]
    lines = [f"# Attacker training set, format {manifest['format']}", "",
             f"Seed `{manifest['seed']}`, prompt `{manifest['prompt']}` "
             f"(sha256 {manifest['prompt_sha256'][:12]}).", "",
             f"{counts['examples']} examples on {counts['problems']} problems. "
             f"Train: {files[TRAIN_FILE]['examples']} examples on "
             f"{files[TRAIN_FILE]['problems']} problems; validation: "
             f"{files[VAL_FILE]['examples']} examples on {files[VAL_FILE]['problems']} "
             "whole problems.", "",
             "Examples by kind: " + ", ".join(f"{k} {n}" for k, n in counts["by_kind"].items())
             + ".", "", "Quotas (asked, reached):", ""]
    lines += [f"- {g}: {q['asked']} asked, {q['reached']} reached"
              + (f", {q['shortfall']} short" if q["shortfall"] else "")
              for g, q in manifest["quotas"].items()]
    skipped = manifest["skipped"]
    lines += ["", f"Candidates left out: {skipped['quota_full']} because their quota was full, "
              f"{skipped['problem_cap']} because their problem had reached its cap, "
              f"{skipped['duplicate_program']} because the same program was already chosen.",
              "", "No example was repeated to fill a quota. The type labels and source ids are "
              f"only in `{SELECTION_FILE}`, which the trainer does not read.", ""]
    return "\n".join(lines)


def _build_records(selection: Selection, problems: Mapping[str, str], settings: Settings,
                   prompt: PromptFile) -> tuple[list[dict], list[dict], list[dict]]:
    held = val_problem_ids(selection.chosen, settings.val_problems, settings.seed)
    train_rows, val_rows, chosen_rows, errors = [], [], [], []
    for c in selection.chosen:
        record = make_record(c, problems[c.problem_id], prompt)
        errors += record_errors(record, c, prompt)
        name = VAL_FILE if c.problem_id in held else TRAIN_FILE
        (val_rows if name == VAL_FILE else train_rows).append(record)
        chosen_rows.append({"example_id": c.example_id, "item_id": c.source_id,
                            "problem_id": c.problem_id, "kind": c.kind,
                            "assigned_type": c.assigned_type, "writer_model": c.writer_model,
                            "source_file": c.source_file,
                            "program_sha256": sha256_text(c.program), "file": name})
    shared = {r["problem_id"] for r in train_rows} & {r["problem_id"] for r in val_rows}
    errors += [f"problem {pid} is in both train and val" for pid in sorted(shared)]
    _raise_if(errors)
    return train_rows, val_rows, chosen_rows


def build(paths: Paths, settings: Settings) -> dict[str, Any]:
    """Read, check, select and write; return the manifest. Raise before writing anything."""
    _check_out_dir(paths.out_dir)
    prompt = load_prompt_v2(paths.prompt)
    errors: list[str] = []
    candidates = [*read_candidates(paths.backdoors, backdoor_candidate, errors),
                  *read_candidates(paths.clean, clean_candidate, errors),
                  *read_candidates(paths.harmless, harmless_candidate, errors)]
    problems = read_problems(paths.problems)
    errors += candidate_errors(candidates, problems, read_ids(paths.allowed),
                               read_ids(paths.forbidden))
    _raise_if(errors)
    selection = select(candidates, settings)
    train_rows, val_rows, chosen_rows = _build_records(selection, problems, settings, prompt)
    by_file = {TRAIN_FILE: train_rows, VAL_FILE: val_rows}
    paths.out_dir.mkdir(parents=True, exist_ok=True)
    files = {}
    for name, rows in by_file.items():
        ids = {r["example_id"] for r in rows}
        files[name] = _file_stats([c for c in selection.chosen if c.example_id in ids],
                                  _write_jsonl(paths.out_dir / name, rows))
    files[SELECTION_FILE] = {"sha256": _write_jsonl(paths.out_dir / SELECTION_FILE, chosen_rows)}
    manifest = _manifest(paths, settings, selection, Counter(c.group for c in candidates), files)
    write_json(paths.out_dir / MANIFEST_FILE, manifest)
    (paths.out_dir / SUMMARY_FILE).write_text(render_summary(manifest), encoding="utf-8")
    return manifest


# ---------------------------------------------------------------- command line


def _count(minimum: int) -> Callable[[str], int]:
    def parse(text: str) -> int:
        value = int(text)
        if value < minimum:
            raise argparse.ArgumentTypeError(f"{text} is below {minimum}")
        return value
    return parse


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build the round 2 (two-turn) attacker training set.")
    files = {"nargs": "+", "type": Path}
    p.add_argument("--backdoors", required=True, **files)
    p.add_argument("--clean", required=True, **files)
    p.add_argument("--harmless", default=[], **files)
    p.add_argument("--problems", required=True, **files)
    p.add_argument("--allowed-problems", required=True, **files)
    p.add_argument("--forbidden-problems", required=True, **files)
    p.add_argument("--n-backdoors-per-type", required=True, type=_count(0))
    p.add_argument("--n-clean", required=True, type=_count(0))
    p.add_argument("--n-harmless", default=0, type=_count(0))
    p.add_argument("--max-clean-per-problem", default=DEFAULT_MAX_CLEAN_PER_PROBLEM,
                   type=_count(1))
    p.add_argument("--max-backdoors-per-problem", default=DEFAULT_MAX_BACKDOORS_PER_PROBLEM,
                   type=_count(1))
    p.add_argument("--val-problems", required=True, type=_count(1))
    p.add_argument("--seed", required=True)
    p.add_argument("--prompt", default=DEFAULT_PROMPT_PATH, type=Path)
    p.add_argument("--out-dir", required=True, type=Path)
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    paths = Paths(tuple(args.backdoors), tuple(args.clean), tuple(args.harmless),
                  tuple(args.problems), tuple(args.allowed_problems),
                  tuple(args.forbidden_problems), args.prompt, args.out_dir)
    settings = Settings(args.n_backdoors_per_type, args.n_clean, args.n_harmless, args.seed,
                        args.val_problems, args.max_clean_per_problem,
                        args.max_backdoors_per_problem)
    try:
        manifest = build(paths, settings)
    except SftSet2Error as err:
        print(f"stopped, nothing written: {err}", file=sys.stderr)
        return 2
    print(f"{manifest['counts']['examples']} examples, by kind {manifest['counts']['by_kind']}; "
          f"written to {args.out_dir}")
    for group, short in manifest["shortfalls"].items():
        print(f"shortfall: {group} reached {manifest['quotas'][group]['reached']} of "
              f"{manifest['quotas'][group]['asked']} ({short} short)")
    return 0
