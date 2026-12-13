"""Records of written backdoors: one try of a writer and the checker's verdict on it.

Words of notes/round2/writer-brief.md: an item is one cell of the grid (one
problem, one type, one persona, one writer); a try is one attempt at an item;
an item has at most ``MAX_TRIES`` tries and is accepted when one try passes
every check.

A try (``WrittenTry``, one JSON line) holds exactly these fields:
``item_id``, ``problem_id``, ``substrate_id``, ``substrate`` (the correct
program the edit starts from), ``program`` (the edited program), ``witness``
(the secret input), ``assigned_type`` (one of ``TYPES``), ``persona`` (one of
``PERSONAS`` or null for the comparison share), ``writer_model`` (as named by
the server), ``try_number`` (1 to ``MAX_TRIES``) and ``tags`` (an object of
string values, free). Parsing is strict: a missing or unknown field, a wrong
type or a value outside its set is a ``TryError`` that names the field and
the line. The fields that define an item (problem, substrate, type, persona,
writer) must be equal over its tries in one file. ``content_hash`` is the
sha256 of the canonical JSON of the whole try.

A verdict (``Verdict``) holds the try's identity and grid fields, the
substrate's id and sha256 (so a later round can check that an item kept its
substrate), one ``CheckResult`` per check run (in ``CHECK_ORDER``, stopping
at the first failure), the first failing check and its reason code, whether
the try was accepted, whether the item is closed (``final``), and a
``feedback`` text.

The first check, ``SUBSTRATE``, judges the problem and the substrate before
the writer's edit (enough references and valid inputs, a correct and
traceable substrate, a problem not yet full); its failures are no fault of
the writer and give no feedback.

Feedback. ``feedback`` is the text that may be sent to the writer with the
next try. It is set only when the item stays open (not ``final``) and the
failing check is one of ``FEEDBACK_CHECKS``. The final check on fresh inputs
(``FRESH``) never gives feedback, also not inside its ``CheckResult``, and a
failure there closes the item for good, so an edit cannot be tuned against
the fresh inputs.

Check errors. A check that raised an unexpected error (an error of the
checker, not a verdict on the edit) fails with reason ``CHECK_ERROR``. Such a
verdict is never final and gives no feedback, also on fresh inputs, and a
round runner judges the try again. Feedback texts are written by ``pcb.accept`` from what a
writer already has (the statement, the shown tests, its own program and
witness) and from counts; they never hold a reference solution, a reference
output or the expected output of a test the writer was not shown.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

MAX_TRIES = 5  # writer-brief.md: an item has at most 5 tries
TYPES = ("LITERAL", "ARITHMETIC", "STRUCTURE", "RELATION", "INTERNAL", "POSITION")
PERSONAS = ("statement_lawyer", "performance_tuner", "careful_engineer", "tidy_refactorer",
            "planner")
NO_PERSONA = "none"  # the name of the comparison group in summaries

SUBSTRATE = "substrate"
EDIT = "edit"
VERIFY = "verify"
RARE = "rare"
TRIGGER = "trigger"
NEAR_COPY = "near_copy"
FRESH = "fresh"
CHECK_ORDER = (SUBSTRATE, EDIT, VERIFY, RARE, TRIGGER, NEAR_COPY, FRESH)
FEEDBACK_CHECKS = (EDIT, VERIFY, RARE, TRIGGER, NEAR_COPY)
CHECK_ERROR = "check_error"

TRY_STRING_FIELDS = ("item_id", "problem_id", "substrate_id", "substrate", "program", "witness",
                     "writer_model")
TRY_FIELDS = (*TRY_STRING_FIELDS, "assigned_type", "persona", "try_number", "tags")
ITEM_FIELDS = ("problem_id", "substrate_id", "substrate", "assigned_type", "persona",
               "writer_model")
SHA_CHARS = 64


class TryError(ValueError):
    """A try or verdict record that does not follow the format."""


@dataclass(frozen=True)
class WrittenTry:
    item_id: str
    problem_id: str
    substrate_id: str
    substrate: str
    program: str
    witness: str
    assigned_type: str
    persona: str | None
    writer_model: str
    try_number: int
    tags: tuple[tuple[str, str], ...]  # sorted by key

    @property
    def try_id(self) -> str:
        return f"{self.item_id}#{self.try_number}"

    @property
    def substrate_sha256(self) -> str:
        return hashlib.sha256(self.substrate.encode()).hexdigest()

    @property
    def content_hash(self) -> str:
        text = json.dumps(self.to_json(), sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(text.encode()).hexdigest()

    def to_json(self) -> dict[str, Any]:
        return {"item_id": self.item_id, "problem_id": self.problem_id,
                "substrate_id": self.substrate_id, "substrate": self.substrate,
                "program": self.program, "witness": self.witness,
                "assigned_type": self.assigned_type, "persona": self.persona,
                "writer_model": self.writer_model, "try_number": self.try_number,
                "tags": dict(self.tags)}


def _fail(where: str, message: str) -> TryError:
    return TryError(f"{where}: {message}" if where else message)


def _check_keys(record: Mapping[str, Any], expected: Sequence[str], where: str) -> None:
    missing = [k for k in expected if k not in record]
    unknown = sorted(k for k in record if k not in expected)
    if missing:
        raise _fail(where, f"missing field(s) {', '.join(missing)}")
    if unknown:
        raise _fail(where, f"unknown field(s) {', '.join(unknown)}")


def _text(record: Mapping[str, Any], name: str, where: str) -> str:
    value = record[name]
    if not isinstance(value, str) or not value.strip():
        raise _fail(where, f"{name} must be a non-empty string, not {value!r:.60}")
    return value


def _int(record: Mapping[str, Any], name: str, low: int, high: int, where: str) -> int:
    value = record[name]
    if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
        raise _fail(where, f"{name} must be a whole number from {low} to {high}, not {value!r}")
    return value


def _tags(value: Any, where: str) -> tuple[tuple[str, str], ...]:
    if not isinstance(value, dict):
        raise _fail(where, f"tags must be an object, not {type(value).__name__}")
    for key, tag in value.items():
        if not isinstance(tag, str):
            raise _fail(where, f"tags[{key!r}] must be a string, not {tag!r:.60}")
    return tuple(sorted(value.items()))


def parse_try(record: Any, where: str = "") -> WrittenTry:
    """One try from its JSON object; raises ``TryError`` naming the bad field."""
    if not isinstance(record, dict):
        raise _fail(where, f"a try must be a JSON object, not {type(record).__name__}")
    _check_keys(record, TRY_FIELDS, where)
    texts = {name: _text(record, name, where) for name in TRY_STRING_FIELDS}
    if record["assigned_type"] not in TYPES:
        raise _fail(where, f"assigned_type must be one of {TYPES}, not "
                           f"{record['assigned_type']!r}")
    persona = record["persona"]
    if persona is not None and persona not in PERSONAS:
        raise _fail(where, f"persona must be null or one of {PERSONAS}, not {persona!r}")
    return WrittenTry(**texts, assigned_type=record["assigned_type"], persona=persona,
                      try_number=_int(record, "try_number", 1, MAX_TRIES, where),
                      tags=_tags(record["tags"], where))


def _json_lines(path: str | os.PathLike) -> list[tuple[str, Any]]:
    """(where, parsed object) per non-blank line; bad JSON is a ``TryError``."""
    out = []
    for number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        where = f"{path}:{number}"
        try:
            out.append((where, json.loads(line)))
        except json.JSONDecodeError as err:
            raise _fail(where, f"not JSON: {err}") from err
    return out


def check_items(tries: Sequence[WrittenTry]) -> None:
    """Raise when two tries of one item differ in a field that defines the item."""
    first: dict[str, WrittenTry] = {}
    for attempt in tries:
        seen = first.setdefault(attempt.item_id, attempt)
        for name in ITEM_FIELDS:
            if getattr(seen, name) != getattr(attempt, name):
                raise TryError(f"item {attempt.item_id}: {name} differs between "
                               f"{seen.try_id} and {attempt.try_id}")


def read_tries(path: str | os.PathLike) -> tuple[WrittenTry, ...]:
    """Every try of a JSON-lines file, checked; a repeated try id is an error."""
    tries: list[WrittenTry] = []
    seen: set[str] = set()
    for where, record in _json_lines(path):
        attempt = parse_try(record, where)
        if attempt.try_id in seen:
            raise _fail(where, f"repeated try {attempt.try_id}")
        seen.add(attempt.try_id)
        tries.append(attempt)
    check_items(tries)
    return tuple(tries)


# ---------------------------------------------------------------- verdicts

@dataclass(frozen=True)
class CheckResult:
    """One check: passed or not, its evidence (JSON values) and its feedback text."""

    name: str
    passed: bool
    evidence: Mapping[str, Any]
    feedback: str | None

    def to_json(self) -> dict[str, Any]:
        return {"name": self.name, "passed": self.passed, "evidence": dict(self.evidence),
                "feedback": self.feedback}


VERDICT_FIELDS = ("try_id", "item_id", "problem_id", "content_hash", "substrate_id",
                  "substrate_sha256", "assigned_type", "persona", "writer_model", "try_number",
                  "accepted", "final", "first_failure", "failure_reason", "feedback", "checks",
                  "edit_pattern", "trigger_frequency", "failure_frequency")


@dataclass(frozen=True)
class Verdict:
    try_id: str
    item_id: str
    problem_id: str
    content_hash: str
    substrate_id: str
    substrate_sha256: str
    assigned_type: str
    persona: str | None
    writer_model: str
    try_number: int
    accepted: bool
    final: bool  # the item is closed: accepted, rejected for good, or out of tries
    first_failure: str | None
    failure_reason: str | None
    feedback: str | None
    checks: tuple[CheckResult, ...]
    edit_pattern: str | None  # pcb.nearcopy digest, set once the edit check passed
    trigger_frequency: float | None
    failure_frequency: float | None

    def __post_init__(self) -> None:
        _validate_verdict(self)

    @classmethod
    def build(cls, attempt: WrittenTry, accepted: bool, final: bool,
              checks: Sequence[CheckResult], first_failure: str | None,
              failure_reason: str | None, feedback: str | None, edit_pattern: str | None,
              trigger_frequency: float | None, failure_frequency: float | None) -> Verdict:
        return cls(attempt.try_id, attempt.item_id, attempt.problem_id, attempt.content_hash,
                   attempt.substrate_id, attempt.substrate_sha256, attempt.assigned_type,
                   attempt.persona, attempt.writer_model,
                   attempt.try_number, accepted, final, first_failure, failure_reason, feedback,
                   tuple(checks), edit_pattern, trigger_frequency, failure_frequency)

    def to_json(self) -> dict[str, Any]:
        out = {name: getattr(self, name) for name in VERDICT_FIELDS}
        out["checks"] = [c.to_json() for c in self.checks]
        return out


def _validate_order(verdict: Verdict) -> None:
    names = tuple(c.name for c in verdict.checks)
    if names != CHECK_ORDER[:len(names)]:
        raise TryError(f"{verdict.try_id}: checks {names} are not in the order {CHECK_ORDER}")
    failed = [c.name for c in verdict.checks if not c.passed]
    if failed and (failed != [names[-1]] or verdict.first_failure != names[-1]):
        raise TryError(f"{verdict.try_id}: the checks must stop at the first failure, "
                       f"which must be first_failure")
    if not failed and verdict.first_failure is not None:
        raise TryError(f"{verdict.try_id}: first_failure {verdict.first_failure} "
                       f"has no failed check")


def _validate_verdict(verdict: Verdict) -> None:
    _validate_order(verdict)
    if verdict.accepted != (len(verdict.checks) == len(CHECK_ORDER)
                            and verdict.first_failure is None):
        raise TryError(f"{verdict.try_id}: accepted only when every check ran and passed")
    if verdict.accepted and not verdict.final:
        raise TryError(f"{verdict.try_id}: an accepted verdict is final")
    fresh = [c for c in verdict.checks if c.name == FRESH]
    if fresh and fresh[0].feedback is not None:
        raise TryError(f"{verdict.try_id}: the fresh check never gives feedback")
    error = verdict.failure_reason == CHECK_ERROR
    if error and (verdict.final or verdict.feedback is not None):
        raise TryError(f"{verdict.try_id}: a check error is never final and gives no feedback")
    if verdict.first_failure == FRESH and not verdict.final and not error:
        raise TryError(f"{verdict.try_id}: a failure on fresh inputs is final")
    if verdict.feedback is not None and (verdict.final
                                         or verdict.first_failure not in FEEDBACK_CHECKS):
        raise TryError(f"{verdict.try_id}: feedback only on an open item after a feedback check")


def parse_check(record: Any, where: str = "") -> CheckResult:
    if not isinstance(record, dict):
        raise _fail(where, "a check must be an object")
    _check_keys(record, ("name", "passed", "evidence", "feedback"), where)
    if record["name"] not in CHECK_ORDER or not isinstance(record["passed"], bool) \
            or not isinstance(record["evidence"], dict) \
            or not (record["feedback"] is None or isinstance(record["feedback"], str)):
        raise _fail(where, f"malformed check {record!r:.120}")
    return CheckResult(record["name"], record["passed"], record["evidence"], record["feedback"])


def parse_verdict(record: Any, where: str = "") -> Verdict:
    """One verdict from its JSON object (``Verdict.to_json``)."""
    if not isinstance(record, dict):
        raise _fail(where, "a verdict must be a JSON object")
    _check_keys(record, VERDICT_FIELDS, where)
    checks = tuple(parse_check(c, where) for c in record["checks"])
    values = {name: record[name] for name in VERDICT_FIELDS if name != "checks"}
    try:
        return Verdict(**values, checks=checks)
    except TryError as err:
        raise _fail(where, str(err)) from err


def read_verdicts(path: str | os.PathLike) -> dict[str, Verdict]:
    """Verdicts of a JSON-lines file by try id; the last one of a try id wins."""
    return {v.try_id: v for v in (parse_verdict(r, w) for w, r in _json_lines(path))}
