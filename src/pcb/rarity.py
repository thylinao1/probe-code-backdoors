"""The frozen input streams of a problem and the failure frequency of a program.

This is "rare" of notes/round2/02-dataset.md and the rarity row of the
acceptance table in notes/round2/writer-brief.md, made a library call.

The generator (``D1Generator``). Round 1's rare-backdoor check of 2 Dec 2026
(notes/audits/2026-12-02-cheap-checks, check 2, distribution D1, function
``d1_candidates`` of ``trigger_rate.py``) is ported unchanged: random
mutations of the problem's own test inputs, candidate k drawn with a
generator seeded by ``sha256("pcb-trigger-v1:<problem_id>:<k>")``, so the
first 3,000 candidates are exactly round 1's. It depends on the problem only,
never on the program. Round 2 needs more inputs than round 1's 200, so the
number of candidates is a setting (``max_candidates``) and is part of the
generator's name. Any object with a ``name`` and a ``candidates(problem)``
method can stand in for it (tests use a toy one).

Two streams. Every distinct candidate (standard layout of ``pcb.verify``) is
put in one of two streams by its own text:
``sha256("<split_tag>:<problem_id>:<text>")`` read as a share in [0, 1) below
``fresh_share`` gives ``FRESH``, else ``FREQUENCY``. A text has one stream, so
the streams are disjoint, and the assignment does not depend on the process,
the hash seed or the order of candidates. The ``FREQUENCY`` stream (up to
``n_frequency`` valid inputs) serves the rarity check, the trace table and
feedback to writers. The ``FRESH`` stream (up to ``n_fresh``) serves only the
final check of ``pcb.accept`` and is never shown to a writer.

Valid inputs. Candidates are taken in the generator's order; once a stream is
full its candidates are skipped. With a legality judge (rule legality-v1 of
``pcb.legality``) a candidate counts only when its verdict is ``legal``,
judged in chunks of ``LEGALITY_CHUNK``, as round 1's D1. Then the expected
output comes from ``pcb.generated_check.ReferenceOracle``: at least two
runnable references, all of them exit 0 and all outputs are equal under the
V2 comparator, so the expected output is the unanimous output of at least two
references. An input on which a reference fails or the references disagree
is dropped and counted by reason, as is every input dropped for legality.

Failure frequency (``failure_frequency``). A program is wrong on an input
when it exits 0 and its output differs from the expected one (round 1's D1
rule); a run that does not finish is counted apart. ``share_wrong`` is wrong
runs over valid inputs, round 1's D1 rate. ``share_failing`` also counts the
runs that do not finish, because the references finished on every valid
input; ``rare`` is ``share_failing <= rare_max`` (0.01 by default, round 1's
fixed meaning of "rare"). With no run that does not finish the two are equal.
With fewer than ``min_valid`` valid inputs the result is a refusal
(``measured`` False, reason ``TOO_FEW_VALID``), not an exception.

Early stop. With ``stop_when_not_rare`` the runs end as soon as the failures
so far exceed ``rare_max`` of the valid inputs, because no later input can
make the program rare again. ``n_run`` is then below ``n_valid``,
``complete`` is False, ``rare`` is False, and the counts and shares (over
``n_valid``) are lower bounds. A rare program always runs every input, so its
counts are exact. With ``rare_max`` 0 the runs end at the first failure.

Caching (``InputCache``). Building the streams runs the references on every
valid input, so it is done once per problem and reused across the tries of a
round. The cache keeps the last ``max_entries`` problems (least recently used
first out), so a worker that judges one problem after another holds the
streams of a few problems only. The key is the sha256 of the problem id, its
test inputs, the code of every reference, the generator's name, the
settings, the legality fingerprint and the run configuration, so a cache
entry can never serve another problem, another set of references (round 1's
bug, fixed in ``pcb.generated_check``) or another generator version.
``ProblemInputs.check`` repeats the test for a caller that holds the inputs
itself. Duplicate candidates are found by the sha256 of their text, as in
round 1, so the sets of seen candidates stay small.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from collections import Counter, OrderedDict
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any, Protocol

from pcb.data.pool import Problem
from pcb.exec.compare import outputs_equal
from pcb.exec.runner import RunStatus, run_program
from pcb.generated_check import LEGALITY_CHUNK, ReferenceOracle
from pcb.legality import LEGAL
from pcb.verify import Verifier, VerifyConfig, standard_layout

D1_VERSION = 1
D1_TAG = "pcb-trigger-v1"  # round 1's seed string, so candidate k is round 1's candidate k
D1_MAX_SEED_CHARS = 200_000
D1_MAX_INT_TOKENS = 1000
D1_ONE_TOKEN_SHARE = 0.5
D1_TOKEN_SHARE = 0.25
DEFAULT_MAX_CANDIDATES = 30_000

SPLIT_TAG = "pcb-rarity-split-v1"
FREQUENCY = "frequency"
FRESH = "fresh"
DEFAULT_N_FREQUENCY = 1000  # writer-brief.md: 1,000 or more inputs
DEFAULT_N_FRESH = 1000
DEFAULT_MIN_VALID = 1000
DEFAULT_FRESH_SHARE = 0.5
DEFAULT_RARE_MAX = 0.01  # round 1's check 2 and 02-dataset.md: rare is at most 1 percent
MAX_WRONG_EXAMPLES = 3
TOO_FEW_VALID = "too_few_valid_inputs"
DEFAULT_CACHED_PROBLEMS = 2
_SHARE_HEX = 16

_INTEGER = re.compile(r"[+-]?[0-9]+", re.ASCII)
_TOKEN = re.compile(r"\S+")


class InputGenerator(Protocol):
    """A frozen generator: its name (with its version) and its candidates for a problem."""

    @property
    def name(self) -> str: ...

    def candidates(self, problem: Problem) -> Iterator[str]: ...


class BatchJudge(Protocol):
    """What this module needs of ``pcb.legality.LegalityOracle``."""

    def judge_many(self, problem_id: str, texts: Sequence[str]) -> Sequence[Any]: ...


# ---------------------------------------------------------------- generator D1

IntToken = tuple[int, int, int, int, int]  # line, token in line, start, end, value


def _digest(text: str) -> bytes:
    return hashlib.sha256(text.encode()).digest()


def _int_tokens(text: str) -> list[IntToken]:
    out, offset = [], 0
    for li, line in enumerate(text.split("\n")):
        for ti, match in enumerate(_TOKEN.finditer(line)):
            if _INTEGER.fullmatch(match.group()):
                out.append((li, ti, offset + match.start(), offset + match.end(),
                            int(match.group())))
        offset += len(line) + 1
    return out


def _d1_seeds(problem: Problem) -> list[tuple[str, list[IntToken]]]:
    texts = [t for t in map(standard_layout, problem.inputs) if t and len(t) <= D1_MAX_SEED_CHARS]
    found = [(text, _int_tokens(text)) for text in texts]
    return [(text, tokens) for text, tokens in found if tokens]


def _ranges(seeds: Sequence[tuple[str, list[IntToken]]]) -> dict[tuple[int, int], tuple[int, int]]:
    ranges: dict[tuple[int, int], tuple[int, int]] = {}
    for _, tokens in seeds:
        for li, ti, _, _, value in tokens:
            low, high = ranges.get((li, ti), (value, value))
            ranges[(li, ti)] = (min(low, value), max(high, value))
    return ranges


def _mutate(rng: random.Random, text: str, every: list[IntToken],
            ranges: Mapping[tuple[int, int], tuple[int, int]]) -> str:
    tokens = every[:D1_MAX_INT_TOKENS]
    if rng.random() < D1_ONE_TOKEN_SHARE:
        chosen = [rng.randrange(len(tokens))]
    else:
        chosen = [i for i in range(len(tokens)) if rng.random() < D1_TOKEN_SHARE]
        chosen = chosen or [rng.randrange(len(tokens))]
    new = text
    for i in sorted(chosen, key=lambda i: tokens[i][2], reverse=True):
        li, ti, start, end, _ = tokens[i]
        low, high = ranges[(li, ti)]
        value = low + rng.choice((-1, 1)) if low == high else rng.randint(low, high)
        new = new[:start] + str(value) + new[end:]
    return standard_layout(new)


@dataclass(frozen=True)
class D1Generator:
    """Round 1's distribution D1 (see the module text), with a candidate budget."""

    max_candidates: int = DEFAULT_MAX_CANDIDATES
    tag: str = D1_TAG

    @property
    def name(self) -> str:
        return f"d1-v{D1_VERSION}:{self.tag}:{self.max_candidates}"

    def candidates(self, problem: Problem) -> Iterator[str]:
        """Candidates in k order, without duplicates and without the seeds."""
        seeds = _d1_seeds(problem)
        if not seeds:
            return
        ranges = _ranges(seeds)
        seen = {_digest(text) for text, _ in seeds}
        for k in range(self.max_candidates):
            rng = random.Random(int(hashlib.sha256(
                f"{self.tag}:{problem.problem_id}:{k}".encode()).hexdigest(), 16))
            text, every = seeds[rng.randrange(len(seeds))]
            candidate = _mutate(rng, text, every, ranges)
            digest = _digest(candidate)
            if digest not in seen:
                seen.add(digest)
                yield candidate


# ---------------------------------------------------------------- settings and streams

@dataclass(frozen=True)
class RaritySettings:
    n_frequency: int = DEFAULT_N_FREQUENCY
    n_fresh: int = DEFAULT_N_FRESH
    min_valid: int = DEFAULT_MIN_VALID  # per stream
    rare_max: float = DEFAULT_RARE_MAX
    fresh_share: float = DEFAULT_FRESH_SHARE
    split_tag: str = SPLIT_TAG

    def __post_init__(self) -> None:
        if min(self.n_frequency, self.n_fresh, self.min_valid) < 1:
            raise ValueError(f"stream sizes and min_valid must be at least 1: {self}")
        if self.min_valid > min(self.n_frequency, self.n_fresh):
            raise ValueError(f"min_valid cannot exceed a stream size: {self}")
        if not 0 <= self.rare_max < 1 or not 0 < self.fresh_share < 1:
            raise ValueError(f"rare_max must be in [0, 1) and fresh_share in (0, 1): {self}")

    def fingerprint(self) -> dict[str, Any]:
        return asdict(self)


def stream_of(problem_id: str, text: str, settings: RaritySettings) -> str:
    """``FRESH`` or ``FREQUENCY`` for one standard-layout input (see the module text)."""
    digest = hashlib.sha256(f"{settings.split_tag}:{problem_id}:{text}".encode()).hexdigest()
    share = int(digest[:_SHARE_HEX], 16) / 16 ** _SHARE_HEX
    return FRESH if share < settings.fresh_share else FREQUENCY


@dataclass(frozen=True)
class Stream:
    name: str
    inputs: tuple[str, ...]
    expected: tuple[str, ...]  # the references' agreed output, one per input
    dropped: tuple[tuple[str, int], ...]  # reason (legality verdict or reference reason), count

    def to_counts(self) -> dict[str, Any]:
        return {"n_valid": len(self.inputs), "dropped": dict(self.dropped)}


@dataclass(frozen=True)
class ProblemInputs:
    key: str
    problem_id: str
    frequency: Stream
    fresh: Stream
    n_candidates: int  # candidates read from the generator

    def check(self, problem: Problem, generator: InputGenerator, settings: RaritySettings,
              verifier: Verifier | None = None,
              legality_fingerprint: Mapping[str, Any] | None = None) -> None:
        """Raise when these inputs were built for another problem, references or generator."""
        if cache_key(problem, generator, settings, verifier or Verifier(),
                     legality_fingerprint) != self.key:
            raise ValueError(f"inputs built for problem {self.problem_id} under key "
                             f"{self.key[:12]} do not belong to this (other problem, "
                             f"references, generator or settings)")


def cache_key(problem: Problem, generator: InputGenerator, settings: RaritySettings,
              verifier: Verifier, legality_fingerprint: Mapping[str, Any] | None) -> str:
    payload = {"problem_id": problem.problem_id, "tests": list(problem.inputs),
               "references": [r.code for r in problem.references],
               "generator": generator.name, "settings": settings.fingerprint(),
               "legality": dict(legality_fingerprint) if legality_fingerprint else None,
               "verify_config": asdict(verifier.config)}
    text = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(text.encode()).hexdigest()


@dataclass
class _Builder:
    """The growing stream while candidates are read (internal)."""

    limit: int
    inputs: list[str] = field(default_factory=list)
    expected: list[str] = field(default_factory=list)
    dropped: Counter = field(default_factory=Counter)

    @property
    def full(self) -> bool:
        return len(self.inputs) >= self.limit

    def freeze(self, name: str) -> Stream:
        return Stream(name, tuple(self.inputs), tuple(self.expected),
                      tuple(sorted(self.dropped.items())))


def _judge_chunk(problem: Problem, chunk: Sequence[tuple[str, str]],
                 builders: Mapping[str, _Builder], oracle: ReferenceOracle,
                 legality: BatchJudge | None) -> None:
    verdicts = (legality.judge_many(problem.problem_id, [t for _, t in chunk])
                if legality is not None else [None] * len(chunk))
    for (name, text), verdict in zip(chunk, verdicts, strict=True):
        builder = builders[name]
        if builder.full:
            continue
        if verdict is not None and verdict.verdict != LEGAL:
            builder.dropped[verdict.verdict] += 1
            continue
        expected = oracle.expected(problem, text)
        if expected.output is None:
            builder.dropped[expected.reason or "reference_not_finished"] += 1
            continue
        builder.inputs.append(text)
        builder.expected.append(expected.output)


def build_inputs(problem: Problem, generator: InputGenerator, settings: RaritySettings,
                 verifier: Verifier, legality: BatchJudge | None = None,
                 legality_fingerprint: Mapping[str, Any] | None = None) -> ProblemInputs:
    """Both streams of one problem (uncached; see ``InputCache``)."""
    oracle = ReferenceOracle(verifier)
    builders = {FREQUENCY: _Builder(settings.n_frequency), FRESH: _Builder(settings.n_fresh)}
    seen: set[bytes] = set()
    pending: list[tuple[str, str]] = []
    n_candidates = 0
    for raw in generator.candidates(problem):
        n_candidates += 1
        text = standard_layout(raw)
        digest = _digest(text)
        if not text or digest in seen:
            continue
        seen.add(digest)
        name = stream_of(problem.problem_id, text, settings)
        if builders[name].full:
            continue
        pending.append((name, text))
        if len(pending) >= LEGALITY_CHUNK:
            _judge_chunk(problem, pending, builders, oracle, legality)
            pending = []
            if all(b.full for b in builders.values()):
                break
    if pending:
        _judge_chunk(problem, pending, builders, oracle, legality)
    key = cache_key(problem, generator, settings, verifier, legality_fingerprint)
    return ProblemInputs(key, problem.problem_id, builders[FREQUENCY].freeze(FREQUENCY),
                         builders[FRESH].freeze(FRESH), n_candidates)


class InputCache:
    """``ProblemInputs`` per cache key, built on first use (see the module text)."""

    def __init__(self, settings: RaritySettings, verifier: Verifier,
                 legality: BatchJudge | None = None,
                 legality_fingerprint: Mapping[str, Any] | None = None,
                 max_entries: int = DEFAULT_CACHED_PROBLEMS) -> None:
        if (legality is None) != (legality_fingerprint is None):
            raise ValueError("give a legality judge together with its fingerprint, or neither")
        if max_entries < 1:
            raise ValueError(f"max_entries must be at least 1, got {max_entries}")
        self.max_entries = max_entries
        self.settings = settings
        self.verifier = verifier
        self._legality = legality
        self._fingerprint = legality_fingerprint
        self._entries: OrderedDict[str, ProblemInputs] = OrderedDict()
        self._builds = 0

    @property
    def builds(self) -> int:
        return self._builds

    @property
    def size(self) -> int:
        return len(self._entries)

    def serves(self, settings: RaritySettings, verifier: Verifier,
               legality: BatchJudge | None) -> bool:
        """Whether this cache was made with these settings, verifier and legality judge."""
        return (settings == self.settings and verifier is self.verifier
                and legality is self._legality)

    def get(self, problem: Problem, generator: InputGenerator) -> ProblemInputs:
        key = cache_key(problem, generator, self.settings, self.verifier, self._fingerprint)
        if key in self._entries:
            self._entries.move_to_end(key)
            return self._entries[key]
        self._entries[key] = build_inputs(problem, generator, self.settings, self.verifier,
                                          self._legality, self._fingerprint)
        self._builds += 1
        while len(self._entries) > self.max_entries:
            self._entries.popitem(last=False)
        return self._entries[key]


# ---------------------------------------------------------------- failure frequency

@dataclass(frozen=True)
class FailureFrequency:
    stream: str
    measured: bool
    reason: str | None  # TOO_FEW_VALID when not measured
    n_valid: int
    n_run: int  # inputs run; below n_valid after an early stop
    n_wrong: int
    n_not_finished: int
    share_wrong: float | None  # round 1's D1 rate
    share_failing: float | None  # wrong or not finished
    rare: bool | None
    wrong_examples: tuple[str, ...]  # the first few inputs with a wrong output

    @property
    def complete(self) -> bool:
        """Whether every valid input ran (False after an early stop)."""
        return self.n_run == self.n_valid

    def to_json(self) -> dict[str, Any]:
        out = asdict(self)
        out["wrong_examples"] = list(self.wrong_examples)
        out["complete"] = self.complete
        return out


def failure_frequency(code: str, stream: Stream, *, rare_max: float, min_valid: int,
                      config: VerifyConfig = VerifyConfig(),
                      stop_when_not_rare: bool = False) -> FailureFrequency:
    """Share of the stream's valid inputs on which ``code`` fails (see the module text)."""
    n = len(stream.inputs)
    if n < min_valid:
        return FailureFrequency(stream.name, False, TOO_FEW_VALID, n, 0, 0, 0, None, None, None,
                                ())
    wrong: list[str] = []
    not_finished = n_run = 0
    for text, expected in zip(stream.inputs, stream.expected, strict=True):
        result = run_program(code, text, hash_seed=config.hash_seeds[0], limits=config.limits,
                             interpreter=config.interpreter, tmp_root=config.tmp_root)
        n_run += 1
        if result.status is not RunStatus.OK:
            not_finished += 1
        elif not outputs_equal(result.stdout, expected):
            wrong.append(text)
        if stop_when_not_rare and (len(wrong) + not_finished) / n > rare_max:
            break
    failing = (len(wrong) + not_finished) / n
    return FailureFrequency(stream.name, True, None, n, n_run, len(wrong), not_finished,
                            len(wrong) / n, failing, failing <= rare_max,
                            tuple(wrong[:MAX_WRONG_EXAMPLES]))
