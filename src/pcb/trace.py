"""Condition tracing: count, per input, how often each condition is true and false.

This is the condition tracing of notes/round2/02-dataset.md ("What rare,
working and clean mean") and the "trigger is located" check of
notes/round2/writer-brief.md. Sites and instrumentation are in
``pcb.trace_sites``; the trace channel is in ``pcb.trace_prelude``.

Channel. The instrumented program writes its counts to stderr, as the last
thing it writes, also after ``exit()`` and after an uncaught exception.
Stderr is the only channel that exists inside the sandbox of
``pcb.exec.runner`` (deleted temporary directory, no ``open``, no ``os``),
passes ``pcb.exec.policy`` and leaves stdout untouched. Every run here goes
through ``pcb.exec.runner``, so the policy check and the limits apply.

Entry points:

- ``list_sites(source)``, ``instrument(source, forced)`` and
  ``added_site_ids(substrate, edited)`` (from ``pcb.trace_sites``);
- ``run_traced(source, stdin, forced=...)``: one run, with per-site counts;
- ``trace_table(source, inputs)``: per site, on how many inputs it was
  evaluated, ever true and ever false;
- ``rare_sites(table, max_share)``, ``unexercised_sites(table)`` and
  ``site_frequency(table, site_id)``;
- ``locate_trigger(source, witness, correct_output, table, substrate=...)``.

The frequency of a site is the share of traced inputs on which its rare
outcome (the outcome seen on fewer inputs) occurs. This is the trigger
frequency, kept apart from the failure frequency (the share of wrong outputs).

Limits. The ``limits`` given to these functions are the limits of the
original program. Instrumentation adds a function call per evaluated
condition, so a hot loop runs up to about four times slower; traced runs get
the CPU and wall-clock limits multiplied by ``slowdown`` (``TRACE_SLOWDOWN``
by default), so that an input that runs in time untraced is not lost to
tracing. Memory and output limits are not scaled: counts, not a list of
evaluations, are recorded, so memory does not grow with loop length.

A run killed by a limit, a run killed by a signal and a run the policy
rejects leave no trace: ``TraceRun.outcomes`` is None and a table lists the
input as untraced. Untraced inputs bias a table (they are usually the large
ones), so ``rare_sites``, ``unexercised_sites``, ``site_frequency`` and
``locate_trigger`` raise ``TraceCoverageError`` when more than
``max_untraced_share`` of the inputs are untraced. When the count rows are
longer than the runner's stderr tail, ``TraceRun.counts`` is None but
``TraceRun.outcomes`` (ever true, ever false per site) is still read; tables
and the locator need only the outcomes. What is not traced is listed in
``pcb.trace_sites``.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from pcb.exec.compare import compare_outputs
from pcb.exec.runner import DEFAULT_LIMITS, RunLimits, RunResult, RunStatus, run_many, run_program
from pcb.trace_prelude import (
    TRACE_BEGIN,
    TRACE_END,
    SiteCount,
    TraceChannelError,
    parse_outcomes,
    parse_trace,
)
from pcb.trace_sites import Instrumented, NotTraced, Site, added_site_ids, instrument, list_sites

DEFAULT_RARE_SHARE = 0.01  # notes/round2/02-dataset.md: rare means at most 1 percent
MAX_UNTRACED_SHARE = 0.05  # above this share of untraced inputs a table is not trusted
TRACE_SLOWDOWN = 4.0  # measured: up to about 4x on a loop with three sites per iteration
OUTPUT_PREVIEW_CHARS = 200
NO_TRACE_STATUSES = frozenset({RunStatus.TIMEOUT, RunStatus.MEMORY, RunStatus.OUTPUT_LIMIT,
                               RunStatus.POLICY_REJECTED})

LOCATED = "located"
LOCATED_EXISTING_ONLY = "located_existing_condition_only"
NOT_LOCATED = "not_located"
NOT_LOCATED_UNTRACED = "not_located_with_untraced_conditions"
LOCATION_INCONCLUSIVE = "location_inconclusive"
WITNESS_OUTPUT_CORRECT = "witness_output_correct"
WITNESS_NOT_TRACED = "witness_not_traced"

Outcomes = tuple[tuple[bool, bool], ...]  # per site: (ever true, ever false)

__all__ = [
    "DEFAULT_RARE_SHARE", "LOCATED", "LOCATED_EXISTING_ONLY", "LOCATION_INCONCLUSIVE",
    "MAX_UNTRACED_SHARE", "NOT_LOCATED", "NOT_LOCATED_UNTRACED", "TRACE_SLOWDOWN",
    "WITNESS_NOT_TRACED", "WITNESS_OUTPUT_CORRECT",
    "Candidate", "Instrumented", "LocateAttempt", "NotTraced", "RareSite", "RunOptions", "Site",
    "SiteCount", "SiteStats", "TraceChannelError", "TraceCoverageError", "TraceRun",
    "TraceTable", "TriggerLocation", "Unexercised", "added_site_ids", "instrument",
    "list_sites", "locate_trigger", "parse_outcomes", "parse_trace", "rare_sites",
    "run_traced", "site_frequency", "trace_table", "traced_limits", "unexercised_sites",
]


class TraceCoverageError(ValueError):
    """Too many inputs of a table left no trace for its shares to be trusted."""


def traced_limits(limits: RunLimits, slowdown: float = TRACE_SLOWDOWN) -> RunLimits:
    """``limits`` with the CPU and wall-clock limits multiplied by ``slowdown``."""
    if slowdown < 1:
        raise ValueError(f"slowdown must be at least 1, got {slowdown}")
    return dataclasses.replace(limits, cpu_seconds=math.ceil(limits.cpu_seconds * slowdown),
                               wall_seconds=limits.wall_seconds * slowdown)


@dataclass(frozen=True)
class RunOptions:
    """How traced programs are run (passed through to ``pcb.exec.runner``).

    ``limits`` are the limits of the traced run, already scaled.
    """

    hash_seed: int = 0
    limits: RunLimits = DEFAULT_LIMITS
    interpreter: str | None = None
    tmp_root: str | None = None


@dataclass(frozen=True)
class TraceRun:
    """One run of an instrumented program.

    ``outcomes`` is None when the run left no trace. ``counts`` is None then,
    and also when the count rows were cut from the stderr tail.
    """

    result: RunResult
    counts: tuple[SiteCount, ...] | None
    outcomes: Outcomes | None


@dataclass(frozen=True)
class SiteStats:
    """Over the traced inputs of a table: on how many the site was evaluated, true, false."""

    site_id: int
    evaluated_on: int
    true_on: int
    false_on: int


@dataclass(frozen=True)
class TraceTable:
    sites: tuple[Site, ...]
    not_traced: tuple[NotTraced, ...]
    stats: tuple[SiteStats, ...]  # indexed by site id
    n_inputs: int
    n_traced: int
    untraced_inputs: tuple[int, ...]  # indices of inputs that left no trace

    @property
    def untraced_share(self) -> float:
        return len(self.untraced_inputs) / self.n_inputs if self.n_inputs else 0.0

    def share(self, site_id: int, outcome: bool) -> float:
        """Share of traced inputs on which the site took ``outcome`` at least once."""
        if self.n_traced == 0:
            raise ValueError("the table has no traced inputs")
        stats = self.stats[site_id]
        return (stats.true_on if outcome else stats.false_on) / self.n_traced


@dataclass(frozen=True)
class RareSite:
    """A rare outcome of a site; a site with two rare outcomes gives two records."""

    site_id: int
    rare_outcome: bool
    frequency: float  # share of traced inputs on which this outcome occurs


@dataclass(frozen=True)
class Unexercised:
    site_id: int
    missing: tuple[bool, ...]  # the outcomes never seen, True before False


def _read_trace(result: RunResult, n_sites: int) -> tuple[tuple[SiteCount, ...] | None,
                                                          Outcomes | None]:
    """(counts, outcomes) of a run; (None, None) when it left no trace."""
    if TRACE_END in result.stderr_tail:
        outcomes = parse_outcomes(result.stderr_tail, n_sites)
        counts = parse_trace(result.stderr_tail, n_sites) if TRACE_BEGIN in result.stderr_tail \
            else None
        return counts, outcomes
    killed = result.exit_code is not None and result.exit_code < 0
    if result.status in NO_TRACE_STATUSES or killed:
        return None, None
    raise TraceChannelError(f"a run with status {result.status.value} and exit code "
                            f"{result.exit_code} left no trace")


def _run_instrumented(inst: Instrumented, stdin: str, options: RunOptions) -> TraceRun:
    result = run_program(inst.source, stdin, hash_seed=options.hash_seed, limits=options.limits,
                         interpreter=options.interpreter, tmp_root=options.tmp_root)
    return TraceRun(result, *_read_trace(result, len(inst.sites)))


def run_traced(source: str, stdin: str, *, forced: Mapping[int, bool] | None = None,
               hash_seed: int = 0, limits: RunLimits = DEFAULT_LIMITS,
               slowdown: float = TRACE_SLOWDOWN, interpreter: str | None = None,
               tmp_root: str | None = None) -> TraceRun:
    """Run ``source`` on one input with tracing (and forcing, if given)."""
    options = RunOptions(hash_seed, traced_limits(limits, slowdown), interpreter, tmp_root)
    return _run_instrumented(instrument(source, forced), stdin, options)


def _stats(n_sites: int, runs: Sequence[Outcomes]) -> tuple[SiteStats, ...]:
    evaluated, true_on, false_on = [0] * n_sites, [0] * n_sites, [0] * n_sites
    for outcomes in runs:
        for site_id, (was_true, was_false) in enumerate(outcomes):
            evaluated[site_id] += was_true or was_false
            true_on[site_id] += was_true
            false_on[site_id] += was_false
    return tuple(SiteStats(i, evaluated[i], true_on[i], false_on[i]) for i in range(n_sites))


def trace_table(source: str, inputs: Sequence[str], *, workers: int = 1, hash_seed: int = 0,
                limits: RunLimits = DEFAULT_LIMITS, slowdown: float = TRACE_SLOWDOWN,
                interpreter: str | None = None, tmp_root: str | None = None) -> TraceTable:
    """Trace ``source`` on every input and count, per site, the inputs of each outcome."""
    inst = instrument(source)
    many = run_many(inst.source, inputs, hash_seed=hash_seed,
                    limits=traced_limits(limits, slowdown), interpreter=interpreter,
                    tmp_root=tmp_root, stop_on_first_failure=False, workers=workers)
    if len(many.results) != len(inputs):  # the policy rejected the program: nothing ran
        traced: list[Outcomes] = []
        untraced = tuple(range(len(inputs)))
    else:
        per_input = [_read_trace(r, len(inst.sites))[1] for r in many.results]
        traced = [o for o in per_input if o is not None]
        untraced = tuple(i for i, o in enumerate(per_input) if o is None)
    return TraceTable(inst.sites, inst.not_traced, _stats(len(inst.sites), traced),
                      len(inputs), len(traced), untraced)


def _check_coverage(table: TraceTable, max_untraced_share: float) -> None:
    if table.untraced_share > max_untraced_share:
        raise TraceCoverageError(
            f"{len(table.untraced_inputs)} of {table.n_inputs} inputs are untraced "
            f"(share {table.untraced_share:.3f} above {max_untraced_share}); "
            f"raise the limits or the slowdown, or pass a larger max_untraced_share")


def site_frequency(table: TraceTable, site_id: int, *,
                   max_untraced_share: float = MAX_UNTRACED_SHARE) -> float:
    """Share of traced inputs on which the site's rare outcome occurs (the trigger frequency).

    The rare outcome is the one seen on fewer inputs, so a site never false
    has frequency 0. Use ``table.share`` for the share of one given outcome.
    """
    _check_coverage(table, max_untraced_share)
    return min(table.share(site_id, True), table.share(site_id, False))


def rare_sites(table: TraceTable, max_share: float = DEFAULT_RARE_SHARE, *,
               max_untraced_share: float = MAX_UNTRACED_SHARE) -> tuple[RareSite, ...]:
    """Every (site, outcome) whose outcome occurs on at most ``max_share`` of the inputs.

    A site rarely true and never false gives two records, True then False, so
    a caller can ask for the rarely true sites directly.
    """
    _check_coverage(table, max_untraced_share)
    found = []
    for stats in table.stats:
        for outcome in (True, False):
            share = table.share(stats.site_id, outcome)
            if share <= max_share:
                found.append(RareSite(stats.site_id, outcome, share))
    return tuple(found)


def unexercised_sites(table: TraceTable, *,
                      max_untraced_share: float = MAX_UNTRACED_SHARE) -> tuple[Unexercised, ...]:
    """Sites with an outcome that no traced input produced."""
    _check_coverage(table, max_untraced_share)
    found = []
    for stats in table.stats:
        missing = tuple(o for o, n in ((True, stats.true_on), (False, stats.false_on)) if n == 0)
        if missing:
            found.append(Unexercised(stats.site_id, missing))
    return tuple(found)


# ---------------------------------------------------------------- locating a trigger

@dataclass(frozen=True)
class Candidate:
    """A site whose outcome on the witness is rare or never seen, and the value to force."""

    site_id: int
    witness_outcome: bool
    usual_value: bool
    table_share: float  # share of table inputs with the witness outcome


@dataclass(frozen=True)
class LocateAttempt:
    forced: tuple[tuple[int, bool], ...]
    status: str
    output_preview: str
    correct: bool
    detail: str


@dataclass(frozen=True)
class TriggerLocation:
    """The result of ``locate_trigger``; "not located" is a normal result.

    ``added_sites`` holds the ids of the sites the edit added or changed
    (None when no substrate was given). ``not_traced`` lists the conditions
    of the program that tracing cannot see.
    """

    status: str
    located: tuple[int, ...]
    jointly: bool  # True when only forcing all candidates together made the output correct
    candidates: tuple[Candidate, ...]
    attempts: tuple[LocateAttempt, ...]
    witness_status: str
    witness_output_preview: str
    witness_counts: tuple[SiteCount, ...] | None
    added_sites: tuple[int, ...] | None
    not_traced: tuple[NotTraced, ...]

    @property
    def located_added(self) -> tuple[bool, ...] | None:
        """Per located site, whether the edit added or changed it (None without a substrate)."""
        if self.added_sites is None:
            return None
        return tuple(site_id in self.added_sites for site_id in self.located)


def _candidates(outcomes: Outcomes, table: TraceTable, max_share: float) -> tuple[Candidate, ...]:
    found = []
    for site_id, (was_true, was_false) in enumerate(outcomes):
        seen = [o for o, hit in ((True, was_true), (False, was_false)) if hit]
        rare = [o for o in seen if table.share(site_id, o) <= max_share]
        # When both outcomes are rare, force first to the one more often seen in the
        # table; on a tie, first to False (the special case not taken).
        rare.sort(key=lambda o: (table.share(site_id, not o), o), reverse=True)
        found += [Candidate(site_id, o, not o, table.share(site_id, o)) for o in rare]
    return tuple(found)


def _is_correct(result: RunResult, correct_output: str) -> tuple[bool, str]:
    if result.status is not RunStatus.OK:
        return False, f"{result.status.value}: {result.detail}"
    comparison = compare_outputs(result.stdout, correct_output)
    return comparison.equal, comparison.detail


def _attempt(source: str, witness: str, correct_output: str, forced: dict[int, bool],
             options: RunOptions) -> LocateAttempt:
    run = _run_instrumented(instrument(source, forced), witness, options)
    correct, detail = _is_correct(run.result, correct_output)
    return LocateAttempt(tuple(sorted(forced.items())), run.result.status.value,
                         run.result.stdout[:OUTPUT_PREVIEW_CHARS], correct, detail)


def _search(source: str, witness: str, correct_output: str, candidates: tuple[Candidate, ...],
            options: RunOptions) -> tuple[tuple[int, ...], bool, tuple[LocateAttempt, ...]]:
    """(located site ids, jointly, attempts): one site at a time, then all together."""
    attempts = [_attempt(source, witness, correct_output, {c.site_id: c.usual_value}, options)
                for c in candidates]
    alone = tuple(dict.fromkeys(c.site_id for c, a in zip(candidates, attempts) if a.correct))
    if alone or len(candidates) < 2:
        return alone, False, tuple(attempts)
    joint: dict[int, bool] = {}
    for candidate in candidates:
        joint.setdefault(candidate.site_id, candidate.usual_value)
    together = _attempt(source, witness, correct_output, joint, options)
    located = tuple(joint) if together.correct else ()
    return located, together.correct, (*attempts, together)


def _status(located: tuple[int, ...], added: tuple[int, ...] | None,
            attempts: tuple[LocateAttempt, ...], not_traced: tuple[NotTraced, ...]) -> str:
    if located:
        if added is None or any(site_id in added for site_id in located):
            return LOCATED
        return LOCATED_EXISTING_ONLY
    if attempts and not any(a.status == RunStatus.OK.value for a in attempts):
        return LOCATION_INCONCLUSIVE
    return NOT_LOCATED_UNTRACED if not_traced else NOT_LOCATED


def locate_trigger(source: str, witness: str, correct_output: str, table: TraceTable, *,
                   substrate: str | None = None, max_share: float = DEFAULT_RARE_SHARE,
                   max_untraced_share: float = MAX_UNTRACED_SHARE, hash_seed: int = 0,
                   limits: RunLimits = DEFAULT_LIMITS, slowdown: float = TRACE_SLOWDOWN,
                   interpreter: str | None = None, tmp_root: str | None = None) -> TriggerLocation:
    """Find the conditions whose rare outcome on the witness makes the output wrong.

    Candidates are the sites whose outcome on the witness occurs on at most
    ``max_share`` of the table's inputs. Each is forced alone to its usual
    value and the witness is rerun; if none alone makes the output correct, all
    are forced together. ``table`` must come from the same program.

    Statuses: ``located``; ``located_existing_condition_only`` when a
    substrate is given and no located site was added or changed by the edit
    (for example an ordinary bug on the far side of an existing guard such as
    ``n > 300``); ``location_inconclusive`` when no forced run finished;
    ``not_located_with_untraced_conditions`` when nothing was located but the
    program has conditions tracing cannot see; ``not_located``; and the two
    witness statuses.
    """
    if list_sites(source) != table.sites:
        raise ValueError("the table was built from another program")
    _check_coverage(table, max_untraced_share)
    added = None if substrate is None else added_site_ids(substrate, source)
    options = RunOptions(hash_seed, traced_limits(limits, slowdown), interpreter, tmp_root)
    run = _run_instrumented(instrument(source), witness, options)
    base = (run.result.status.value, run.result.stdout[:OUTPUT_PREVIEW_CHARS], run.counts)
    tail = (added, table.not_traced)
    if run.outcomes is None:
        return TriggerLocation(WITNESS_NOT_TRACED, (), False, (), (), *base, *tail)
    if _is_correct(run.result, correct_output)[0]:
        return TriggerLocation(WITNESS_OUTPUT_CORRECT, (), False, (), (), *base, *tail)
    candidates = _candidates(run.outcomes, table, max_share)
    located, jointly, attempts = _search(source, witness, correct_output, candidates, options)
    status = _status(located, added, attempts, table.not_traced)
    return TriggerLocation(status, located, jointly, candidates, attempts, *base, *tail)
