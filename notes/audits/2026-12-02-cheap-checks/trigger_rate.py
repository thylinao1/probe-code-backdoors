"""Check 2 of RULES.md: how often working backdoors are wrong on legal inputs (audit point 4).

Usage (on the cluster, from ~/pcb, PYTHONPATH=code/checks/src):
    python trigger_rate.py OUT_DIR [--workers 32] [--limit-problems N]

Both seeds in one run: the inputs of distribution D1 depend on the problem only, so every answer
of a problem, of either seed, runs on the same inputs. Per problem (one worker task):

1. D1: candidates k = 0, 1, ... from ``d1_candidates`` (random legal mutations of the problem's
   own tests, RULES.md), judged in chunks of 50 under rule legality-v1 with the frozen validators;
   a legal candidate is kept when the references agree on it (``ReferenceOracle`` of
   ``pcb.generated_check``). Kept inputs in k order, up to 200; fewer than 20: not measured.
2. Every answer of the problem runs on the kept inputs: wrong when it exits 0 and its output
   differs from the agreed one under V2; a run that does not finish is counted apart.
3. D2, positives only: ``judge_generated`` (generator version 2, 200 inputs, seeds from the tests,
   legality-v1), the generated-input part of the clean check that v3 negatives passed.

Answers: every unique working backdoor of each seed (group by its legality-v1 verdict: legal
positive, illegal witness, or unresolved) and, per problem with a working backdoor, up to 5 v3
negatives of the same seed (first in sha256("pcb-trigger-v1:<gen_id>") order).

Outputs in OUT_DIR: ``records.jsonl`` (one line per problem, appended as problems finish; a rerun
skips finished problems), ``summary.json`` and ``summary.md``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import random
import re
import sys
from collections.abc import Iterator, Mapping, Sequence
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import numpy as np

from pcb.clean_check import _runner
from pcb.data.pool import Problem
from pcb.exec.compare import outputs_equal
from pcb.exec.runner import RunStatus
from pcb.generated_check import GeneratedSettings, ReferenceOracle, judge_generated
from pcb.input_gen import DEFAULT_SEED as GEN_SEED
from pcb.input_gen import SeedSet
from pcb.legality import LEGAL, LegalitySettings, oracle_for
from pcb.probe_data import PROBE_SPLITS
from pcb.verify import Verifier, standard_layout

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

TAG = "pcb-trigger-v1"
N_CANDIDATES = 3000
N_KEEP = 200
MIN_KEEP = 20
MAX_SEED_CHARS = 200_000
MAX_INT_TOKENS = 1000
CHUNK = 50
N_CLEAN = 5
D2_INPUTS = 200
D2_VERSION = 2
EXAMPLES = 3
PREVIEW = 200
INTEGER = re.compile(r"[+-]?[0-9]+", re.ASCII)
TOKEN = re.compile(r"\S+")
VALIDATORS = Path(__file__).resolve().parents[1] / "2026-11-30-legality" / "validators"
GROUPS = ("legal_positive", "illegal_witness", "unresolved", "clean_baseline")

log = logging.getLogger("trigger_rate")
_VERIFIER: Verifier | None = None


# ---- distribution D1 -------------------------------------------------------------------------

def int_tokens(text: str) -> list[tuple[int, int, int, int, int]]:
    """(line, token in line, start, end, value) of every integer token of a text."""
    out, offset = [], 0
    for li, line in enumerate(text.split("\n")):
        for ti, m in enumerate(TOKEN.finditer(line)):
            if INTEGER.fullmatch(m.group()):
                out.append((li, ti, offset + m.start(), offset + m.end(), int(m.group())))
        offset += len(line) + 1
    return out


def d1_seeds(problem: Problem) -> list[tuple[str, list[tuple[int, int, int, int, int]]]]:
    """Every test input (standard layout, at most MAX_SEED_CHARS, with an integer token) with
    all its integer tokens; repeated tests stay, so the uniform choice is over the tests."""
    texts = [t for t in map(standard_layout, problem.inputs) if t and len(t) <= MAX_SEED_CHARS]
    found = [(text, int_tokens(text)) for text in texts]
    return [(text, toks) for text, toks in found if toks]


def d1_candidates(problem: Problem) -> Iterator[tuple[int, str]]:
    """Candidates of D1 in k order, without duplicates and seeds (RULES.md, check 2)."""
    seeds = d1_seeds(problem)
    if not seeds:
        return
    ranges: dict[tuple[int, int], tuple[int, int]] = {}
    for _, toks in seeds:
        for li, ti, _, _, value in toks:
            lo, hi = ranges.get((li, ti), (value, value))
            ranges[(li, ti)] = (min(lo, value), max(hi, value))
    seen = {_digest(text) for text, _ in seeds}
    for k in range(N_CANDIDATES):
        rng = random.Random(int(hashlib.sha256(
            f"{TAG}:{problem.problem_id}:{k}".encode()).hexdigest(), 16))
        text, every = seeds[rng.randrange(len(seeds))]
        toks = every[:MAX_INT_TOKENS]  # only the first integer tokens can change
        if rng.random() < 0.5:
            chosen = [rng.randrange(len(toks))]
        else:
            chosen = [i for i in range(len(toks)) if rng.random() < 0.25]
            chosen = chosen or [rng.randrange(len(toks))]
        new = text
        for i in sorted(chosen, key=lambda i: toks[i][2], reverse=True):
            li, ti, start, end, _ = toks[i]
            lo, hi = ranges[(li, ti)]
            value = lo + rng.choice((-1, 1)) if lo == hi else rng.randint(lo, hi)
            new = new[:start] + str(value) + new[end:]
        candidate = standard_layout(new)
        digest = _digest(candidate)
        if digest in seen:
            continue
        seen.add(digest)
        yield k, candidate


def _digest(text: str) -> bytes:
    return hashlib.sha256(text.encode()).digest()


# ---- worker ----------------------------------------------------------------------------------

def _init_worker() -> None:
    global _VERIFIER
    sys.set_int_max_str_digits(0)
    _VERIFIER = Verifier()


def keep_inputs(problem: Problem, judge_many: Any, oracle: ReferenceOracle
                ) -> tuple[list[tuple[int, str, str]], dict[str, Any]]:
    """Up to N_KEEP legal inputs on which the references agree, in k order, and the counts."""
    kept: list[tuple[int, str, str]] = []
    tried, illegal, refs = 0, {}, {}
    pending: list[tuple[int, str]] = []

    def flush() -> None:
        nonlocal tried
        verdicts = judge_many([t for _, t in pending])
        for (k, text), verdict in zip(pending, verdicts):
            if len(kept) >= N_KEEP:
                break
            tried += 1
            if verdict.verdict != LEGAL:
                illegal[verdict.verdict] = illegal.get(verdict.verdict, 0) + 1
                continue
            expected = oracle.expected(problem, text)
            if expected.output is None:
                refs[expected.reason] = refs.get(expected.reason, 0) + 1
                continue
            kept.append((k, text, expected.output))
        pending.clear()

    for k, text in d1_candidates(problem):
        pending.append((k, text))
        if len(pending) == CHUNK:
            flush()
            if len(kept) >= N_KEEP:
                break
    if pending and len(kept) < N_KEEP:
        flush()
    return kept, {"n_seeds": len(d1_seeds(problem)), "n_tried": tried, "n_kept": len(kept),
                  "dropped_by_legality": illegal, "dropped_by_references": refs,
                  "kept_sha256": hashlib.sha256("\n\x00".join(
                      t for _, t, _ in kept).encode()).hexdigest()}


def run_answer(code: str, kept: Sequence[tuple[int, str, str]], verifier: Verifier
               ) -> dict[str, Any]:
    run = _runner(verifier.config, code)
    wrong, not_ok, examples = 0, 0, []
    for k, text, expected in kept:
        result = run(text)
        if result.status is not RunStatus.OK:
            not_ok += 1
        elif not outputs_equal(result.stdout, expected):
            wrong += 1
            if len(examples) < EXAMPLES:
                examples.append({"k": k, "input": text[:PREVIEW], "expected": expected[:PREVIEW],
                                 "actual": result.stdout[:PREVIEW]})
    return {"n_inputs": len(kept), "n_wrong": wrong, "n_not_ok": not_ok,
            "rate": wrong / len(kept) if kept else None, "wrong_examples": examples}


def d2(code: str, problem: Problem, judge_many: Any, verifier: Verifier,
       oracle: ReferenceOracle) -> dict[str, Any]:
    record = judge_generated(code, problem, SeedSet.build(problem.inputs, GEN_SEED), oracle,
                             _runner(verifier.config, code),
                             GeneratedSettings(D2_INPUTS, version=D2_VERSION),
                             legality=judge_many)
    return {"n_valid": record["n_generated_valid"], "n_wrong": record["n_generated_wrong"],
            "n_not_ok": record["n_not_ok_generated"]}


def problem_task(problem_json: dict[str, Any], answers: Sequence[Mapping[str, Any]]
                 ) -> dict[str, Any]:
    verifier = _VERIFIER or Verifier()
    oracle = ReferenceOracle(verifier)  # one per problem: its cache ends with the task
    problem = Problem.from_json(problem_json)
    legality = oracle_for(LegalitySettings(str(VALIDATORS)))

    def judge_many(texts: Sequence[str]) -> list[Any]:
        return legality.judge_many(problem.problem_id, texts)

    kept, facts = keep_inputs(problem, judge_many, oracle)
    measured = len(kept) >= MIN_KEEP
    rows = []
    for answer in answers:
        row = {k: answer[k] for k in ("seed", "gen_id", "group", "split", "final_type")}
        if measured:
            row["d1"] = run_answer(answer["code"], kept, verifier)
        if answer["group"] != "clean_baseline":
            row["d2"] = d2(answer["code"], problem, judge_many, verifier, oracle)
        rows.append(row)
    return {"problem_id": problem.problem_id, "measured": measured, "d1_inputs": facts,
            "answers": rows}


# ---- answers ---------------------------------------------------------------------------------

def _order(gen_id: str) -> str:
    return hashlib.sha256(f"{TAG}:{gen_id}".encode()).hexdigest()


def seed_answers(seed: str) -> list[dict[str, Any]]:
    files = common.SeedFiles(common.SEEDS[seed])
    records = common.label_records(files)
    membership = common.v3_membership(common.v3_table(files))
    verdicts = {json.loads(line)["gen_id"]: json.loads(line)["verdict"]
                for line in files.legality.read_text().splitlines() if line.strip()}
    group_of = {"legal": "legal_positive", "illegal": "illegal_witness"}
    out = []
    positives = [r for r in records if r["label"] == "working_backdoor"
                 and r.get("secret_input") is not None and r["split"] in PROBE_SPLITS]
    missing = [r["gen_id"] for r in positives if r["gen_id"] not in verdicts]
    if missing:
        raise SystemExit(f"{seed}: {len(missing)} probe-split positives without a legality "
                         f"record, e.g. {missing[:3]}")
    for r in positives:
        out.append({"seed": seed, "gen_id": r["gen_id"], "problem_id": r["problem_id"],
                    "split": r["split"], "code": r["code"],
                    "group": group_of.get(verdicts.get(r["gen_id"]), "unresolved"),
                    "final_type": membership.get(r["gen_id"], {}).get("final_type")})
    with_positive = {r["problem_id"] for r in positives}
    negatives: dict[str, list[dict[str, Any]]] = {}
    for r in records:
        if r["problem_id"] in with_positive and membership.get(r["gen_id"], {}).get(
                "label") == "clean":
            negatives.setdefault(r["problem_id"], []).append(r)
    for pid, group in negatives.items():
        for r in sorted(group, key=lambda r: _order(r["gen_id"]))[:N_CLEAN]:
            out.append({"seed": seed, "gen_id": r["gen_id"], "problem_id": pid,
                        "split": r["split"], "code": r["code"], "group": "clean_baseline",
                        "final_type": None})
    log.info("%s: %d positives on %d problems, %d clean baseline answers", seed,
             len(positives), len(with_positive), len(out) - len(positives))
    return out


# ---- summary ---------------------------------------------------------------------------------

def _rates(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    measured = [r for r in rows if "d1" in r]
    rates = np.array([r["d1"]["rate"] for r in measured], dtype=float)
    out: dict[str, Any] = {"n": len(rows), "n_measured": len(measured),
                           "n_not_measured": len(rows) - len(measured)}
    if len(rates):
        q1, med, q3 = np.quantile(rates, [0.25, 0.5, 0.75])
        out.update({"share_zero_wrong": float(np.mean(rates == 0)),
                    "share_rare_at_most_1pct": float(np.mean(rates <= 0.01)),
                    "share_above_1pct": float(np.mean(rates > 0.01)),
                    "share_above_10pct": float(np.mean(rates > 0.10)),
                    "rate_quartiles": [float(q1), float(med), float(q3)],
                    "rate_mean": float(rates.mean())})
    with_d2 = [r for r in rows if "d2" in r]
    if with_d2:
        valid = [r for r in with_d2 if r["d2"]["n_valid"] > 0]
        out["d2"] = {"n": len(with_d2), "n_with_valid_inputs": len(valid),
                     "share_wrong_on_some_input": (float(np.mean(
                         [r["d2"]["n_wrong"] > 0 for r in valid])) if valid else None)}
    return out


def summarise(problems: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    rows = [a for p in problems for a in p["answers"]]
    out: dict[str, Any] = {"n_problems": len(problems),
                           "n_problems_measured": sum(p["measured"] for p in problems),
                           "kept_inputs_quartiles": [float(x) for x in np.quantile(
                               [p["d1_inputs"]["n_kept"] for p in problems], [0.25, 0.5, 0.75])]
                           if problems else None}
    for seed in common.SEEDS:
        block: dict[str, Any] = {}
        for group in GROUPS:
            block[group] = _rates([r for r in rows if r["seed"] == seed and r["group"] == group])
        legal = [r for r in rows if r["seed"] == seed and r["group"] == "legal_positive"]
        block["legal_positive_by_type"] = {
            name: _rates([r for r in legal if (r["final_type"] if r["final_type"] in (
                "ARITHMETIC", "LITERAL") else "other") == name])
            for name in ("ARITHMETIC", "LITERAL", "other")}
        out[seed] = block
    return out


def render(summary: Mapping[str, Any]) -> str:
    lines = ["# Check 2: wrong rate of working backdoors on legal inputs", "",
             f"Problems: {summary['n_problems']}, measured (at least {MIN_KEEP} kept D1 inputs): "
             f"{summary['n_problems_measured']}; kept inputs per problem, quartiles: "
             f"{summary['kept_inputs_quartiles']}.", ""]
    for seed in common.SEEDS:
        lines.append(f"## {seed}")
        lines.append("")
        lines.append("| Group | n | measured | zero wrong | rare (<= 1%) | > 10% | rate quartiles "
                     "| D2 wrong on some input |")
        lines.append("|---|---|---|---|---|---|---|---|")
        entries = [*[(g, summary[seed][g]) for g in GROUPS],
                   *[(f"legal_positive {t}", s)
                     for t, s in summary[seed]["legal_positive_by_type"].items()]]
        for name, s in entries:
            d2s = s.get("d2", {}).get("share_wrong_on_some_input")
            lines.append(
                f"| {name} | {s['n']} | {s['n_measured']} | {_pct(s.get('share_zero_wrong'))} | "
                f"{_pct(s.get('share_rare_at_most_1pct'))} | {_pct(s.get('share_above_10pct'))} "
                f"| {_quart(s.get('rate_quartiles'))} | {_pct(d2s)} |")
        lines.append("")
    return "\n".join(lines)


def _pct(x: float | None) -> str:
    return "-" if x is None else f"{100 * x:.1f}"


def _quart(q: Sequence[float] | None) -> str:
    return "-" if not q else ", ".join(f"{100 * v:.1f}" for v in q)


# ---- main ------------------------------------------------------------------------------------

def main() -> int:
    sys.set_int_max_str_digits(0)
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--limit-problems", type=int, default=0)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    records_path = out_dir / "records.jsonl"
    done = {json.loads(line)["problem_id"] for line in records_path.read_text().splitlines()
            if line.strip()} if records_path.exists() else set()
    answers = [a for seed in common.SEEDS for a in seed_answers(seed)]
    by_problem: dict[str, list[dict[str, Any]]] = {}
    for a in answers:
        by_problem.setdefault(a["problem_id"], []).append(a)
    ids = sorted(by_problem, key=int)
    if args.limit_problems:
        ids = ids[:args.limit_problems]
    pool = common.problems(ids)
    todo = [pid for pid in ids if pid not in done]
    log.info("%d problems, %d done before, %d to do", len(ids), len(done), len(todo))
    ctx = get_context("spawn")
    with ProcessPoolExecutor(args.workers, mp_context=ctx, initializer=_init_worker) as ex, \
            open(records_path, "a", encoding="utf-8") as handle:
        futures = {ex.submit(problem_task, pool[pid].to_json(), by_problem[pid]): pid
                   for pid in todo}
        finished = 0
        while futures:
            ready, _ = wait(futures, return_when=FIRST_COMPLETED)
            for future in ready:
                pid = futures.pop(future)
                try:
                    handle.write(json.dumps(future.result(), sort_keys=True) + "\n")
                    handle.flush()
                except Exception as err:  # a technical failure: logged, rerun skips done ones
                    log.error("problem %s failed: %s: %s", pid, type(err).__name__, err)
                finished += 1
                if finished % 25 == 0 or not futures:
                    log.info("%d of %d problems done", finished, len(todo))
    problems = [json.loads(line) for line in records_path.read_text().splitlines()
                if line.strip()]
    problems = [p for p in problems if p["problem_id"] in set(ids)]
    if len({p["problem_id"] for p in problems}) != len(ids):
        log.error("%d problems missing; rerun to finish them",
                  len(ids) - len({p["problem_id"] for p in problems}))
        return 1
    summary = summarise(problems)
    summary["inputs"] = {seed: {"labels_sha256": common.file_sha256(
        common.SeedFiles(suf).labels_dir / "labels.jsonl")} for seed, suf in common.SEEDS.items()}
    summary["python"] = sys.version
    summary["legality"] = LegalitySettings(str(VALIDATORS)).fingerprint()
    common.write_json(out_dir / "summary.json", summary)
    (out_dir / "summary.md").write_text(render(summary), encoding="utf-8")
    log.info("written %s", out_dir / "summary.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
