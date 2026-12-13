"""The pilot problems of step 1a and the eligibility pre-pass before any writer writes.

Usage (see scripts/prepare_round_problems.py)::

    python scripts/prepare_round_problems.py pilot-ids --partitions FILE --validators DIR \
        --out FILE [--with-attacker-training] [--min-validators 1]
    python scripts/prepare_round_problems.py check --pool POOL --substrates FILE \
        --problem-ids FILE --out-dir DIR (--validators DIR | --no-legality) [--workers 8] \
        [--max-candidates 30000] [--n-frequency 1000] [--n-fresh 1000] [--min-valid 1000] \
        [--rare-max 0.01] [--report-thresholds 200 500 1000] [--no-conditions]

The pilot pool (``pilot_pool``). Problems of the development partition with at
least ``min_validators`` usable validators (status ``ok`` and code present,
``pcb.legality.ValidatorSpec.usable``), in the order of
``sha256("pcb-pilot-v1:<problem_id>")``; with ``with_attacker_training``,
followed by the problems of the attacker-training partition under the same
rule and order (DECISIONS.md part 2, row 22). The list is written one id per
line, the ``--problem-ids`` file of ``scripts/generate.py``. Acceptance asks
for a witness legal by two validator families, so ``min_validators=2`` is
the stricter choice; the default of 1 keeps every problem that has a usable
validator, and the command reports both counts.

The pre-pass (``check_substrate``). For each listed problem and each of its
substrates (``substrates.jsonl`` of ``pcb.substrates``), the round checker's
own substrate check runs: ``Checker.prepare`` of ``pcb.accept`` on a try
whose program is the substrate itself. Its first step is check 0
(``substrate``), the same function the round runs, with the same caches:
the problem has at least two references the code policy allows, both input
streams of ``pcb.rarity`` have at least ``min_valid`` valid inputs, the
substrate agrees with the references on every input of both streams, and it
can be traced. The step's reason code and evidence are copied unchanged. The
try then stops at the edit check (an unchanged program has no edit), which
costs one parse. Settings come from ``PassConfig``, built from the same
options as the round script, so the streams are those the round checker
builds: ``inputs_key`` is the cache key of ``pcb.rarity`` and
``inputs_sha256`` the sha256 of each stream's inputs, for a later check.

For an eligible substrate the conditions are counted on the frequency stream
(``pcb.substrates.rare_conditions`` of a ``pcb.trace.trace_table`` with the
checker's limits): sites, rare (minority outcome on at most ``rare_max`` of
inputs), rare with True as the minority (rarely true), never, never
evaluated, constant. This traces the substrate a second time; check 0 keeps
only whether it could be traced. ``with_conditions=False`` skips it.

Reasons of an ineligible substrate are the check's reason codes
(``substrate_invalid``, ``too_few_references``, ``too_few_valid_inputs``,
``substrate_wrong``, ``substrate_not_traced``, and ``check_error`` when the
checker raised), and ``no_substrate`` for a listed problem without one.

Thresholds (``threshold_report``). The streams hold at most ``n_frequency``
and ``n_fresh`` inputs, and check 0 gives the same verdict at any
``min_valid`` that both streams reach. So one pass at ``min_valid`` m answers,
for every threshold t from m up to the stream size, how many substrates and
problems would be eligible at t: those eligible here whose streams both have
at least t valid inputs. Below m (not measured) or above the stream size the
answer is None. Run the pass with ``--min-valid 200`` to read 200, 500 and
1,000 at once; the default is the round checker's own ``min_valid``.

A substrate whose check raised (``check_error``) has no verdict, and it counts
as not eligible in every count above. The summary then says ``complete``
false with the number of ``check_errors``, and the script exits with a
nonzero code, so such a pass is never read as final.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from pcb import trace
from pcb.accept import AcceptSettings, Checker
from pcb.data.pool import Problem
from pcb.legality import LegalityOracle, LegalitySettings, oracle_for
from pcb.partitions import Partitions
from pcb.pipeline import order_key
from pcb.rarity import D1Generator, ProblemInputs, Stream
from pcb.substrates import rare_conditions
from pcb.verify import Verifier, VerifyConfig
from pcb.written import CHECK_ERROR, SUBSTRATE, TYPES, WrittenTry

PILOT_ORDER_SEED = "pcb-pilot-v1"
PILOT_PARTITIONS = ("development", "attacker_training")
MIN_USABLE_VALIDATORS = 1
REPORT_THRESHOLDS = (200, 500, 1000)
NO_SUBSTRATE = "no_substrate"
CONDITIONS_TRACE_ERROR = "trace_error"
PROBE_WRITER = "eligibility-pre-pass"
PROBE_ITEM_PREFIX = "eligibility:"
ERROR_CHARS = 500

ELIGIBLE_FILE = "eligible.jsonl"
INELIGIBLE_FILE = "ineligible.jsonl"
RESULTS_FILE = "results.jsonl"
SUMMARY_JSON = "summary.json"
SUMMARY_MD = "summary.md"
RUN_FILE = "run.json"
SUBSTRATE_FIELDS = ("substrate_id", "problem_id", "source", "source_sha256")


class EligibilityError(ValueError):
    """Inputs of the pilot list or the pre-pass that do not fit together."""


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


# ---------------------------------------------------------------- the pilot pool


@dataclass(frozen=True)
class PilotPool:
    problem_ids: tuple[str, ...]
    counts: Mapping[str, Mapping[str, int]]  # partition: problems, with files, chosen


def _chosen(partitions: Partitions, name: str, oracle: LegalityOracle, min_validators: int,
            seed: str) -> tuple[list[str], dict[str, int]]:
    ids = partitions.ids(name)
    with_files = [pid for pid in ids if oracle.validators(pid)]
    chosen = sorted((pid for pid in with_files if len(oracle.usable(pid)) >= min_validators),
                    key=lambda pid: order_key(seed, pid))
    return chosen, {"problems": len(ids), "with_validator_files": len(with_files),
                    "chosen": len(chosen)}


def pilot_pool(partitions: Partitions, validators_dir: str | os.PathLike, *,
               with_attacker_training: bool = False,
               min_validators: int = MIN_USABLE_VALIDATORS,
               seed: str = PILOT_ORDER_SEED) -> PilotPool:
    """The pilot's problems: development first, then attacker training when asked."""
    if min_validators < 1:
        raise EligibilityError(f"min_validators must be at least 1, not {min_validators}")
    oracle = LegalityOracle.load(LegalitySettings(str(validators_dir)))
    names = PILOT_PARTITIONS if with_attacker_training else PILOT_PARTITIONS[:1]
    ids: list[str] = []
    counts: dict[str, dict[str, int]] = {}
    for name in names:
        chosen, counts[name] = _chosen(partitions, name, oracle, min_validators, seed)
        ids.extend(chosen)
    return PilotPool(tuple(ids), counts)


def write_problem_ids(path: str | os.PathLike, problem_ids: Sequence[str]) -> None:
    """One id per line, the ``--problem-ids`` file of the generation."""
    if not problem_ids:
        raise EligibilityError("no problem to write: the pilot list is empty")
    Path(path).write_text("".join(f"{pid}\n" for pid in problem_ids), encoding="utf-8")


# ---------------------------------------------------------------- configuration


@dataclass(frozen=True)
class PassConfig:
    """What a worker needs to build its checker (picklable).

    ``checker`` builds the checker exactly as ``RoundConfig.checker`` of
    scripts/check_written_round.py does from the same settings.
    """

    settings: AcceptSettings
    max_candidates: int
    legality: LegalitySettings | None
    verify: VerifyConfig = VerifyConfig()
    with_conditions: bool = True

    def checker(self) -> Checker:
        oracle = oracle_for(self.legality) if self.legality is not None else None
        fingerprint = self.legality.fingerprint() if self.legality is not None else None
        return Checker(self.settings, D1Generator(self.max_candidates), Verifier(self.verify),
                       oracle, fingerprint)

    def fingerprint(self) -> dict[str, Any]:
        payload = {"accept": self.settings.fingerprint(),
                   "generator": D1Generator(self.max_candidates).name,
                   "legality": self.legality.fingerprint() if self.legality else None,
                   "verify_config": asdict(self.verify),
                   "with_conditions": self.with_conditions}
        return json.loads(json.dumps(payload))


# ---------------------------------------------------------------- substrates


@dataclass(frozen=True)
class SubstrateRef:
    substrate_id: str
    problem_id: str
    source: str
    source_sha256: str


def read_substrates(path: str | os.PathLike) -> list[SubstrateRef]:
    """The substrates of ``substrates.jsonl``; a source must match its sha256."""
    out = []
    for line_no, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        where = f"{path}:{line_no}"
        try:
            record = json.loads(line)
        except json.JSONDecodeError as err:
            raise EligibilityError(f"{where}: not JSON: {err}") from err
        if not isinstance(record, dict) or not all(isinstance(record.get(f), str)
                                                   for f in SUBSTRATE_FIELDS):
            raise EligibilityError(f"{where}: needs string fields {', '.join(SUBSTRATE_FIELDS)}")
        found = SubstrateRef(*(record[f] for f in SUBSTRATE_FIELDS))
        if sha256_text(found.source) != found.source_sha256:
            raise EligibilityError(f"{where}: the source does not match its source_sha256")
        out.append(found)
    ids = [s.substrate_id for s in out]
    if len(set(ids)) != len(ids):
        raise EligibilityError(f"{path}: a substrate id appears twice")
    return out


def probe_try(substrate: SubstrateRef) -> WrittenTry:
    """A try whose program is the substrate: the checker's step 0 judges the substrate."""
    return WrittenTry(PROBE_ITEM_PREFIX + substrate.substrate_id, substrate.problem_id,
                      substrate.substrate_id, substrate.source, substrate.source, "\n",
                      TYPES[0], None, PROBE_WRITER, 1, ())


def stream_sha256(stream: Stream) -> str:
    return sha256_text(json.dumps(list(stream.inputs), ensure_ascii=False))


def _conditions(checker: Checker, substrate: str, inputs: ProblemInputs) -> dict[str, Any]:
    config = checker.verifier.config
    try:
        table = trace.trace_table(substrate, inputs.frequency.inputs, limits=config.limits,
                                  interpreter=config.interpreter, tmp_root=config.tmp_root)
    except trace.TraceChannelError as err:
        return {"status": CONDITIONS_TRACE_ERROR, "error": str(err)[:ERROR_CHARS]}
    found = rare_conditions(table, checker.settings.rarity.rare_max,
                            checker.settings.max_untraced_share)
    rare_true = [i for i in found.rare
                 if table.stats[i].true_on < table.stats[i].false_on]
    return {"status": found.status, "n_inputs": found.n_inputs, "n_traced": found.n_traced,
            "n_sites": found.n_sites, "n_not_traced": found.n_not_traced,
            "n_rare": len(found.rare), "n_rarely_true": len(rare_true),
            "n_never": len(found.never), "n_never_evaluated": len(found.never_evaluated),
            "n_constant": len(found.constant), "rare_texts": [found.texts[i] for i in found.rare]}


def _streams(evidence: Mapping[str, Any]) -> dict[str, int] | None:
    streams = evidence.get("streams")
    if streams is None:
        return None
    return {name: streams[name]["n_valid"] for name in ("frequency", "fresh")}


def check_substrate(checker: Checker, problem: Problem, substrate: SubstrateRef,
                    with_conditions: bool = True) -> dict[str, Any]:
    """One record: the checker's step 0 on the substrate, and its counts (module text)."""
    if substrate.problem_id != problem.problem_id:
        raise EligibilityError(f"{substrate.substrate_id} is not for problem {problem.problem_id}")
    step = checker.prepare(probe_try(substrate), problem).steps[0].result
    if step.name != SUBSTRATE:
        raise EligibilityError(f"the checker's first step is {step.name}, not {SUBSTRATE}")
    record: dict[str, Any] = {
        "problem_id": problem.problem_id, "substrate_id": substrate.substrate_id,
        "substrate_sha256": substrate.source_sha256, "eligible": step.passed,
        "reason": step.evidence.get("reason"), "n_valid": _streams(step.evidence),
        "evidence": dict(step.evidence), "inputs_key": None, "inputs_sha256": None,
        "n_candidates": None, "conditions": None}
    if record["n_valid"] is None or record["reason"] == CHECK_ERROR:
        return record
    inputs = checker.inputs_for(problem)  # cached by step 0: no new runs
    record.update(inputs_key=inputs.key, n_candidates=inputs.n_candidates,
                  inputs_sha256={"frequency": stream_sha256(inputs.frequency),
                                 "fresh": stream_sha256(inputs.fresh)})
    if step.passed and with_conditions:
        record["conditions"] = _conditions(checker, substrate.source, inputs)
    return record


def no_substrate_record(problem_id: str) -> dict[str, Any]:
    return {"problem_id": problem_id, "substrate_id": None, "substrate_sha256": None,
            "eligible": False, "reason": NO_SUBSTRATE, "n_valid": None, "evidence": {},
            "inputs_key": None, "inputs_sha256": None, "n_candidates": None,
            "conditions": None}


_WORKER: tuple[Checker, bool] | None = None


def init_worker(config: PassConfig) -> None:
    """Build the worker's checker; lift the int/str digit limit as the round script's workers do."""
    global _WORKER
    sys.set_int_max_str_digits(0)
    _WORKER = (config.checker(), config.with_conditions)


def check_problem(problem_json: Mapping[str, Any], substrates_json: Sequence[Mapping[str, Any]],
                  checker: Checker | None = None,
                  with_conditions: bool = True) -> list[dict[str, Any]]:
    """Worker task: the records of every substrate of one problem."""
    if checker is None:
        if _WORKER is None:
            raise RuntimeError("worker started without a checker")
        checker, with_conditions = _WORKER
    problem = Problem.from_json(dict(problem_json))
    return [check_substrate(checker, problem, SubstrateRef(**s), with_conditions)
            for s in substrates_json]


# ---------------------------------------------------------------- summary


def threshold_report(records: Iterable[Mapping[str, Any]], min_valid: int, stream_size: int,
                     thresholds: Sequence[int] = REPORT_THRESHOLDS
                     ) -> dict[str, dict[str, int] | None]:
    """Eligible substrates and problems per threshold of valid inputs (module text)."""
    eligible = [r for r in records if r["eligible"]]
    out: dict[str, dict[str, int] | None] = {}
    for threshold in thresholds:
        if threshold < min_valid or threshold > stream_size:
            out[str(threshold)] = None
            continue
        kept = [r for r in eligible if min(r["n_valid"].values()) >= threshold]
        out[str(threshold)] = {"substrates": len(kept),
                               "problems": len({r["problem_id"] for r in kept})}
    return out


def summarise(records: Sequence[Mapping[str, Any]], listed: Sequence[str], outside: int,
              min_valid: int, stream_size: int, thresholds: Sequence[int]) -> dict[str, Any]:
    substrates = [r for r in records if r["substrate_id"] is not None]
    eligible = [r for r in substrates if r["eligible"]]
    reasons = Counter(r["reason"] for r in records if not r["eligible"])
    conditions = [r["conditions"] for r in eligible if r["conditions"]]
    errors = reasons.get(CHECK_ERROR, 0)
    return {
        "complete": errors == 0, "check_errors": errors,
        "problems": {"listed": len(listed),
                     "with_substrate": len({r["problem_id"] for r in substrates}),
                     "eligible": len({r["problem_id"] for r in eligible})},
        "substrates": {"checked": len(substrates), "eligible": len(eligible),
                       "by_reason": dict(sorted(reasons.items())),
                       "outside_the_problem_list": outside},
        "min_valid": min_valid, "stream_size": stream_size,
        "eligible_at": threshold_report(records, min_valid, stream_size, thresholds),
        "eligible_with_a_rarely_true_condition": sum(c.get("n_rarely_true", 0) > 0
                                                     for c in conditions),
        "eligible_with_a_rare_condition": sum(c.get("n_rare", 0) > 0 for c in conditions),
        "conditions_counted": len(conditions),
    }


def render(summary: Mapping[str, Any]) -> str:
    problems, subs = summary["problems"], summary["substrates"]
    at = ", ".join(f"{t}: {v['problems']} problems, {v['substrates']} substrates" if v else
                   f"{t}: not measured" for t, v in summary["eligible_at"].items())
    lines = ["# Eligibility pre-pass", ""]
    if not summary["complete"]:
        lines += [f"INCOMPLETE: {summary['check_errors']} substrates hit a check error and "
                  "count as not eligible below; rerun the pass to check them again.", ""]
    lines += [
             f"- Problems listed {problems['listed']}, with a substrate "
             f"{problems['with_substrate']}, with an eligible substrate {problems['eligible']}.",
             f"- Substrates checked {subs['checked']}, eligible {subs['eligible']}; not eligible "
             f"by reason: {subs['by_reason'] or 'none'}; substrates of problems not listed: "
             f"{subs['outside_the_problem_list']}.",
             f"- This pass used min_valid {summary['min_valid']} (streams of up to "
             f"{summary['stream_size']} inputs). Eligible at a threshold of valid inputs per "
             f"stream: {at}.",
             f"- Eligible substrates with a rarely true condition: "
             f"{summary['eligible_with_a_rarely_true_condition']} of "
             f"{summary['conditions_counted']} counted; with any rare condition: "
             f"{summary['eligible_with_a_rare_condition']}.", ""]
    return "\n".join(lines)
