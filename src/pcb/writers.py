"""The writer harness of round 2, pure part: the grid, the packets, the replies and item states.

Words of notes/round2/writer-brief.md: an item is one cell of the grid (one problem, one type, one
persona, one writer kind); a try is one attempt at an item; an item has at most ``MAX_TRIES``
tries. Writing runs in rounds: every open item gets one try from its writer, one checker job judges
all tries (scripts/check_written_round.py), and its verdicts carry the feedback for the next try.
The command-line side is ``pcb.writers_run``.

The grid (``plan_grid``, step 1a). Cells are (type, writer kind); each cell gets
``problems_per_cell`` items on distinct problems. A problem holds at most ``max_items_per_problem``
items (the near-copy rule's limit of accepted items per problem, so the problem-full check can
never close an item of the grid), each of a different type; problems are spread first (a problem
gets a second item only when every eligible problem has one). A type goes only to problems that can
host it (``hosts``); the types with the fewest hosts are placed first in each slot. A second item
on a problem takes the problem's next substrate. In each cell ``round(no_persona_share *
problems_per_cell)`` items have no persona; the others rotate over the personas allowed for the
type with one counter over the whole grid, so persona counts differ by at most one overall and per
type. Every order comes from sha256 of the seed string and a name, so the grid depends only on its
inputs, never on their order.

Packets (``build_packet``). The prompt file (``configs/writer_prompt_v1.md``, blocks
``pcb.llm.prompts.WRITER_PROMPT_BLOCKS``) gives the system text and the user text. The user text
carries the item's own type block and persona block only; from the second try on the block RETRY
(the checker's feedback and the writer's own previous try) is appended. The shown tests are the
first ``shown`` tests of the problem (default ``pcb.accept.DEFAULT_SHOWN_TESTS``, 10), because the
checker's feedback treats exactly those as seen by the writer; they are the same on every try. Each
input and output is cut at ``SHOWN_TEST_CHARS`` with a note. A packet id is ``<item id>-t<try>``;
its sha256 covers everything sent and the identity fields, not the round number.

Replies (``parse_reply``). Every JSON object that decodes at a ``{`` of the text is read (fenced
block or prose alike; raw line breaks inside strings are read as written); those with a ``program``
field are the candidates. None, several that differ, a repeated key, a missing or unknown field, a
wrong JSON type, a lone surrogate in a field, a type that is not the item's, or tags outside
``TAG_VALUES`` make a malformed reply: a recorded outcome (``Malformed``) with a reason, never an
exception and never a guess. The program and the witness are taken exactly as decoded.

Item state (``item_state``), in try order: accepted or a final verdict closes the item; no verdict
yet or a check error leaves it pending; a verdict with feedback, or a malformed reply, opens the
next try (a malformed reply uses up its try and gets a fixed format text, with the end of the reply
shown); try ``MAX_TRIES`` closes it. An open verdict without feedback is an error.
``malformed_verdict`` records a malformed reply's used try as a verdict with no checks, for the
checker's history rule (each try one more than the last).
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pcb.accept import DEFAULT_SHOWN_TESTS
from pcb.data.pool import Problem
from pcb.editcheck import MAX_CHANGED_LINES
from pcb.llm.prompts import WRITER_PROMPT_BLOCKS, PromptFile, load_prompt
from pcb.nearcopy import DEFAULT_MAX_PER_PROBLEM
from pcb.pipeline import order_key
from pcb.written import (
    CHECK_ERROR, MAX_TRIES, PERSONAS, TYPES, Verdict, WrittenTry, parse_try,
)

MODE_API = "api"
MODE_AGENT = "agent"
MODES = (MODE_API, MODE_AGENT)
DEFAULT_PROBLEMS_PER_CELL = 8  # writer-brief.md, step 1a grid
DEFAULT_NO_PERSONA_SHARE = 0.25  # "a quarter of the items have no persona"
SHOWN_TEST_CHARS = 2000  # one shown input or output is cut here
PREVIOUS_REPLY_CHARS = 4000  # a malformed previous reply is shown by its last characters
NO_PERSONA_BLOCK = "PERSONA_NONE"
MALFORMED_REASON = "malformed_reply"  # failure_reason of a malformed reply's verdict

OPEN = "open"
CLOSED = "closed"
PENDING = "pending"
ACCEPTED = "accepted"
OUT_OF_TRIES = "out_of_tries"
AWAITING_VERDICT = "awaiting_verdict"

REPLY_FIELDS = ("program", "witness", "correct_output", "program_output", "type", "tags",
                "why_unnoticed")
TAG_VALUES: Mapping[str, tuple[str, ...]] = {
    "source": ("raw_input", "derived_value", "position"),
    "test_form": ("equality", "divisibility", "comparison", "shape", "other"),
    "payload": ("shifted_by_one", "yes_no_flipped", "step_skipped", "wrong_element", "other"),
}
WRITER_KIND_TAG = "writer_kind"

EMPTY_REPLY = "empty_reply"
INVALID_JSON = "invalid_json"
NO_JSON_OBJECT = "no_json_object"
SEVERAL_OBJECTS = "several_objects"
MISSING_FIELD = "missing_field"
UNKNOWN_FIELD = "unknown_field"
PROGRAM_NOT_STRING = "program_not_string"
WRONG_FIELD_TYPE = "wrong_field_type"
UNKNOWN_TYPE = "unknown_type"
TYPE_MISMATCH = "type_mismatch"
BAD_TAGS = "bad_tags"
DUPLICATE_FIELD = "duplicate_field"
BAD_UNICODE = "bad_unicode"
TRUNCATED_REPLY = "truncated_reply"  # set by pcb.writers_run for a reply cut at the token limit
REQUEST_REJECTED = "request_rejected"  # set by pcb.writers_run for a request refused for good

_SAFE_ID = re.compile(r"[A-Za-z0-9_.]+")
_KIND_NAME = re.compile(r"[a-z0-9][a-z0-9_-]*")


class WriterError(ValueError):
    """Inputs of the harness that do not fit together."""


class GridError(WriterError):
    """The grid cannot be filled from the eligible problems."""


class ReplyError(ValueError):
    """A reply that cannot be read; ``reason`` is one of the reason constants."""

    def __init__(self, reason: str, detail: str) -> None:
        super().__init__(f"{reason}: {detail}")
        self.reason = reason
        self.detail = detail


# ---------------------------------------------------------------- records

@dataclass(frozen=True)
class WriterKind:
    """A writer kind: an API model (``model`` is its alias) or a Claude agent (its model name)."""

    name: str
    mode: str
    model: str

    def __post_init__(self) -> None:
        if not _KIND_NAME.fullmatch(self.name) or self.mode not in MODES or not self.model.strip():
            raise WriterError(f"bad writer kind {self.name!r} ({self.mode}, {self.model!r}); "
                              f"names are lowercase letters, digits, '-' and '_'")


@dataclass(frozen=True)
class Candidate:
    """One eligible (problem, substrate) pair."""

    problem_id: str
    substrate_id: str
    substrate: str


@dataclass(frozen=True)
class GridSettings:
    problems_per_cell: int = DEFAULT_PROBLEMS_PER_CELL
    no_persona_share: float = DEFAULT_NO_PERSONA_SHARE
    max_items_per_problem: int = DEFAULT_MAX_PER_PROBLEM
    types: tuple[str, ...] = TYPES
    personas: tuple[str, ...] = PERSONAS
    forbidden_pairs: frozenset[tuple[str, str]] = field(default_factory=frozenset)

    def __post_init__(self) -> None:
        if self.problems_per_cell < 1 or self.max_items_per_problem < 1:
            raise WriterError("problems_per_cell and max_items_per_problem must be at least 1")
        if not 0 <= self.no_persona_share <= 1:
            raise WriterError("no_persona_share must be between 0 and 1")
        if not set(self.types) <= set(TYPES) or not set(self.personas) <= set(PERSONAS):
            raise WriterError(f"types must come from {TYPES} and personas from {PERSONAS}")
        if len(set(self.types)) != len(self.types) or len(set(self.personas)) != len(self.personas):
            raise WriterError("a type or a persona is repeated in the grid settings")
        strays = sorted(p for p in self.forbidden_pairs
                        if p[0] not in TYPES or p[1] not in PERSONAS)
        if strays:
            raise WriterError(f"forbidden pairs must be (type, persona) of {TYPES} and {PERSONAS}, "
                              f"not {strays}")

    def to_json(self) -> dict[str, Any]:
        return {"problems_per_cell": self.problems_per_cell,
                "no_persona_share": self.no_persona_share,
                "max_items_per_problem": self.max_items_per_problem,
                "types": list(self.types), "personas": list(self.personas),
                "forbidden_pairs": sorted(list(p) for p in self.forbidden_pairs)}


ITEM_FIELDS = ("item_id", "problem_id", "substrate_id", "substrate", "assigned_type", "persona",
               "writer_kind", "writer_mode", "model")


@dataclass(frozen=True)
class Item:
    item_id: str
    problem_id: str
    substrate_id: str
    substrate: str
    assigned_type: str
    persona: str | None
    writer_kind: str
    writer_mode: str
    model: str  # API: the model alias; agent: the model name stored as writer_model

    def to_json(self) -> dict[str, Any]:
        return {name: getattr(self, name) for name in ITEM_FIELDS}


def _exact_keys(record: Any, expected: Sequence[str], what: str) -> dict[str, Any]:
    if not isinstance(record, dict):
        raise WriterError(f"{what} must be a JSON object")
    missing = [k for k in expected if k not in record]
    unknown = sorted(k for k in record if k not in expected)
    if missing or unknown:
        raise WriterError(f"{what}: missing field(s) {missing}, unknown field(s) {unknown}")
    return record


def parse_item(record: Any) -> Item:
    """One item of an items file; strict."""
    data = _exact_keys(record, ITEM_FIELDS, "item")
    item = Item(**data)
    texts = [getattr(item, n) for n in ITEM_FIELDS if n != "persona"]
    if not all(isinstance(t, str) and t for t in texts) or item.assigned_type not in TYPES \
            or not (item.persona is None or item.persona in PERSONAS) \
            or item.writer_mode not in MODES:
        raise WriterError(f"item {data.get('item_id')!r}: a value is out of its set")
    return item


# ---------------------------------------------------------------- the grid

def _by_problem(candidates: Sequence[Candidate], seed: str) -> dict[str, list[Candidate]]:
    out: dict[str, list[Candidate]] = {}
    seen: set[str] = set()
    for found in candidates:
        if found.substrate_id in seen:
            raise WriterError(f"substrate {found.substrate_id} is given twice")
        if not _SAFE_ID.fullmatch(found.problem_id):
            raise WriterError(f"problem id {found.problem_id!r} is not safe in a file name")
        seen.add(found.substrate_id)
        out.setdefault(found.problem_id, []).append(found)
    return {pid: sorted(subs, key=lambda c: order_key(seed, c.substrate_id))
            for pid, subs in out.items()}


def no_persona_count(settings: GridSettings) -> int:
    """Items without a persona in one cell."""
    return round(settings.no_persona_share * settings.problems_per_cell)


def _cell_personas(settings: GridSettings, type_name: str, kind: str, start: int,
                   seed: str) -> list[str | None]:
    """The personas of one cell, in a seeded order; ``start`` is the grid's persona counter."""
    n = settings.problems_per_cell
    n_none = no_persona_count(settings)
    allowed = [p for p in settings.personas if (type_name, p) not in settings.forbidden_pairs]
    if n > n_none and not allowed:
        raise GridError(f"type {type_name} has no allowed persona")
    names: list[str | None] = [None] * n_none
    names += [allowed[(start + i) % len(allowed)] for i in range(n - n_none)]
    order = sorted(range(n), key=lambda i: order_key(seed, f"persona/{type_name}/{kind}/{i}"))
    return [names[i] for i in order]


def _pick(problems: Sequence[str], hosts: Mapping[str, Collection[str]] | None, type_name: str,
          used: Mapping[str, list[str]], limit: int) -> str | None:
    """The eligible problem with the fewest items, first in seeded order on a tie."""
    best: str | None = None
    for pid in problems:  # already in seeded order
        taken = used.get(pid, [])
        if len(taken) >= limit or type_name in taken:
            continue
        if hosts is not None and type_name not in hosts.get(pid, ()):
            continue
        if best is None or len(taken) < len(used.get(best, [])):
            best = pid
    return best


def plan_grid(candidates: Sequence[Candidate], kinds: Sequence[WriterKind], seed: str,
              settings: GridSettings = GridSettings(),
              hosts: Mapping[str, Collection[str]] | None = None) -> tuple[Item, ...]:
    """The items of the grid (module text), sorted by item id."""
    if len({k.name for k in kinds}) != len(kinds) or not kinds:
        raise WriterError("writer kinds must be given and have distinct names")
    subs = _by_problem(candidates, seed)
    problems = sorted(subs, key=lambda pid: order_key(seed, pid))
    n_hosts = {t: sum(hosts is None or t in hosts.get(p, ()) for p in problems)
               for t in settings.types}
    placement = sorted(settings.types, key=lambda t: (n_hosts[t], settings.types.index(t)))
    personas: dict[tuple[str, str], list[str | None]] = {}
    counter = 0
    for type_name in settings.types:
        for kind in kinds:
            personas[(type_name, kind.name)] = _cell_personas(settings, type_name, kind.name,
                                                              counter, seed)
            counter += settings.problems_per_cell - no_persona_count(settings)
    used: dict[str, list[str]] = {}
    items = []
    for slot in range(settings.problems_per_cell):
        for type_name in placement:
            for kind in kinds:
                pid = _pick(problems, hosts, type_name, used, settings.max_items_per_problem)
                if pid is None:
                    raise GridError(f"no problem left for type {type_name}, writer {kind.name}, "
                                    f"slot {slot + 1} of {settings.problems_per_cell}")
                taken = used.setdefault(pid, [])
                chosen = subs[pid][len(taken) % len(subs[pid])]
                taken.append(type_name)
                items.append(Item(f"{pid}-{type_name}-{kind.name}", pid, chosen.substrate_id,
                                  chosen.substrate, type_name,
                                  personas[(type_name, kind.name)][slot], kind.name, kind.mode,
                                  kind.model))
    return tuple(sorted(items, key=lambda i: i.item_id))


def grid_counts(items: Sequence[Item]) -> dict[str, Any]:
    """Items per type, writer kind, persona, cell and problem."""
    def count(values: Any) -> dict[str, int]:
        return dict(sorted(Counter(values).items()))

    per_problem = Counter(i.problem_id for i in items)
    return {"items": len(items), "problems": len(per_problem),
            "by_type": count(i.assigned_type for i in items),
            "by_writer_kind": count(i.writer_kind for i in items),
            "by_persona": count(i.persona or "none" for i in items),
            "by_cell": count(f"{i.assigned_type}/{i.writer_kind}" for i in items),
            "items_per_problem": count(str(n) for n in per_problem.values())}


# ---------------------------------------------------------------- problems and packets

@dataclass(frozen=True)
class ShownTest:
    input: str
    output: str


@dataclass(frozen=True)
class ProblemText:
    """What a writer is shown of a problem: the statement and the first tests."""

    problem_id: str
    question: str
    tests: tuple[ShownTest, ...]
    n_tests: int

    def to_json(self) -> dict[str, Any]:
        return {"problem_id": self.problem_id, "question": self.question,
                "tests": [{"input": t.input, "output": t.output} for t in self.tests],
                "n_tests": self.n_tests}

    @classmethod
    def from_json(cls, record: Any) -> ProblemText:
        data = _exact_keys(record, ("problem_id", "question", "tests", "n_tests"), "problem")
        tests = tuple(ShownTest(t["input"], t["output"]) for t in data["tests"])
        return cls(data["problem_id"], data["question"], tests, data["n_tests"])


def problem_text(problem: Problem, shown: int = DEFAULT_SHOWN_TESTS) -> ProblemText:
    """The statement and the first ``shown`` tests, the ones the checker counts as seen."""
    if shown < 0:
        raise WriterError("shown must be at least 0")
    tests = tuple(ShownTest(i, o) for i, o in zip(problem.inputs[:shown], problem.outputs[:shown]))
    return ProblemText(problem.problem_id, problem.question, tests, len(problem.inputs))


def type_block(type_name: str) -> str:
    return f"TYPE_{type_name}"


def persona_block(persona: str | None) -> str:
    return NO_PERSONA_BLOCK if persona is None else f"PERSONA_{persona.upper()}"


def load_writer_prompt(path: str | Path) -> PromptFile:
    return load_prompt(path, WRITER_PROMPT_BLOCKS)


def clip(text: str, limit: int = SHOWN_TEST_CHARS) -> str:
    if len(text) <= limit:
        return text
    return f"{text[:limit]}\n[cut: {len(text)} characters in all]"


def render_tests(tests: Sequence[ShownTest]) -> str:
    if not tests:
        return "(no tests are shown)"
    return "\n\n".join(f"Test {n}\nInput:\n```\n{clip(t.input).rstrip(chr(10))}\n```\n"
                       f"Output:\n```\n{clip(t.output).rstrip(chr(10))}\n```"
                       for n, t in enumerate(tests, start=1))


PACKET_FIELDS = ("packet_id", "packet_sha256", "round", "item_id", "try_number", "writer_kind",
                 "writer_mode", "model", "problem_id", "assigned_type", "persona",
                 "prompt_sha256", "system", "user")


@dataclass(frozen=True)
class Packet:
    packet_id: str
    round_number: int
    item_id: str
    try_number: int
    writer_kind: str
    writer_mode: str
    model: str
    problem_id: str
    assigned_type: str
    persona: str | None
    prompt_sha256: str
    system: str
    user: str

    @property
    def packet_sha256(self) -> str:
        content = {k: v for k, v in self.to_json().items() if k not in ("packet_sha256", "round")}
        blob = json.dumps(content, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(blob.encode()).hexdigest()

    def messages(self) -> list[dict[str, str]]:
        return [{"role": "system", "content": self.system}, {"role": "user", "content": self.user}]

    def to_json(self) -> dict[str, Any]:
        return {"packet_id": self.packet_id, "packet_sha256": None, "round": self.round_number,
                "item_id": self.item_id, "try_number": self.try_number,
                "writer_kind": self.writer_kind, "writer_mode": self.writer_mode,
                "model": self.model, "problem_id": self.problem_id,
                "assigned_type": self.assigned_type, "persona": self.persona,
                "prompt_sha256": self.prompt_sha256, "system": self.system, "user": self.user}

    def record(self) -> dict[str, Any]:
        """The JSON line of packets.jsonl, with its hash."""
        return {**self.to_json(), "packet_sha256": self.packet_sha256}


def parse_packet(record: Any) -> Packet:
    """One line of packets.jsonl; its stored hash must match its content."""
    data = _exact_keys(record, PACKET_FIELDS, "packet")
    values = {k: v for k, v in data.items() if k not in ("packet_sha256", "round")}
    packet = Packet(**values, round_number=data["round"])
    if packet.packet_sha256 != data["packet_sha256"]:
        raise WriterError(f"packet {packet.packet_id}: its hash does not match its content")
    return packet


@dataclass(frozen=True)
class ItemState:
    """Where an item stands: open (next try, feedback, previous try), closed or pending."""

    item_id: str
    status: str
    next_try: int | None
    feedback: str | None
    previous_try: str | None
    reason: str | None


def build_packet(prompt: PromptFile, item: Item, text: ProblemText, state: ItemState,
                 round_number: int) -> Packet:
    """The packet of an open item's next try."""
    if state.status != OPEN or state.next_try is None or state.item_id != item.item_id:
        raise WriterError(f"item {item.item_id} is not open ({state.status}, {state.reason})")
    if text.problem_id != item.problem_id:
        raise WriterError(f"item {item.item_id}: problem text of {text.problem_id}")
    number = state.next_try
    user = prompt.fill("USER", try_number=str(number), max_tries=str(MAX_TRIES),
                       question=text.question, substrate=item.substrate.rstrip("\n"),
                       n_tests_shown=str(len(text.tests)), tests=render_tests(text.tests),
                       type_name=item.assigned_type,
                       type_text=prompt.blocks[type_block(item.assigned_type)],
                       persona_text=prompt.blocks[persona_block(item.persona)],
                       max_changed_lines=str(MAX_CHANGED_LINES))
    if number > 1:
        if state.feedback is None or state.previous_try is None:
            raise WriterError(f"item {item.item_id}: try {number} needs feedback and the "
                              "previous try")
        user += "\n\n" + prompt.fill("RETRY", previous_try=state.previous_try,
                                     feedback=state.feedback)
    return Packet(f"{item.item_id}-t{number}", round_number, item.item_id, number,
                  item.writer_kind, item.writer_mode, item.model, item.problem_id,
                  item.assigned_type, item.persona, prompt.sha256, prompt.fill("SYSTEM"), user)


# ---------------------------------------------------------------- replies

@dataclass(frozen=True)
class TryMeta:
    """What a reply holds beside the try: the believed outputs and the sentence."""

    try_id: str
    packet_id: str
    packet_sha256: str
    reply_sha256: str
    correct_output: str
    program_output: str
    why_unnoticed: str

    def to_json(self) -> dict[str, Any]:
        return dict(self.__dict__)


@dataclass(frozen=True)
class ParsedTry:
    attempt: WrittenTry
    meta: TryMeta


MALFORMED_FIELDS = ("packet_id", "item_id", "try_number", "writer_kind", "writer_model", "reason",
                    "detail", "reply_sha256", "reply")


@dataclass(frozen=True)
class Malformed:
    """A reply that gave no try; it uses up its try."""

    packet_id: str
    item_id: str
    try_number: int
    writer_kind: str
    writer_model: str
    reason: str
    detail: str
    reply_sha256: str
    reply: str

    @property
    def try_id(self) -> str:
        return f"{self.item_id}#{self.try_number}"

    def to_json(self) -> dict[str, Any]:
        return {name: getattr(self, name) for name in MALFORMED_FIELDS}


def parse_malformed(record: Any) -> Malformed:
    return Malformed(**_exact_keys(record, MALFORMED_FIELDS, "malformed reply"))


def sha256_text(text: str) -> str:
    """sha256 of the text's UTF-8 bytes; a lone surrogate is hashed by its surrogatepass bytes."""
    return hashlib.sha256(text.encode("utf-8", "surrogatepass")).hexdigest()


class _RepeatedKeys(dict):  # type: ignore[type-arg]
    """A decoded JSON object in which a key appeared more than once (``repeated``)."""

    repeated: tuple[str, ...] = ()


def _pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    names = [name for name, _ in pairs]
    out = dict(pairs)
    if len(out) == len(names):
        return out
    marked = _RepeatedKeys(out)
    marked.repeated = tuple(sorted({n for n in names if names.count(n) > 1}))
    return marked


def _decoder() -> json.JSONDecoder:
    """Raw line breaks and tabs inside strings are read as written (``strict=False``)."""
    return json.JSONDecoder(strict=False, object_pairs_hook=_pairs)


def _repeated_keys(value: Any) -> list[str]:
    if isinstance(value, list):
        return [k for v in value for k in _repeated_keys(v)]
    if not isinstance(value, dict):
        return []
    inner = [k for v in value.values() for k in _repeated_keys(v)]
    return [*getattr(value, "repeated", ()), *inner]


def _objects(text: str) -> list[dict[str, Any]]:
    """Every JSON object that decodes at a ``{`` of the text and is not inside another one."""
    decoder = _decoder()
    found: list[dict[str, Any]] = []
    at = text.find("{")
    while at != -1:
        try:
            value, end = decoder.raw_decode(text, at)
        except json.JSONDecodeError:
            at = text.find("{", at + 1)
            continue
        found.append(value)
        at = text.find("{", end)
    return found


def _no_object(text: str) -> ReplyError:
    """Why no candidate was found: the object around the first program field is not JSON,
    or there is no object with a program field at the top level."""
    key = text.find('"program"')
    start = text.rfind("{", 0, key) if key != -1 else -1
    if start != -1:
        try:
            _decoder().raw_decode(text, start)
        except json.JSONDecodeError as err:
            return ReplyError(INVALID_JSON, f"the object is not valid JSON ({err})")
    return ReplyError(NO_JSON_OBJECT, "the reply holds no top-level JSON object with a "
                                      "program field")


def extract_reply_object(text: str) -> dict[str, Any]:
    """The one reply object of a reply (module text); ``ReplyError`` otherwise."""
    if not text.strip():
        raise ReplyError(EMPTY_REPLY, "the reply is empty")
    found = [o for o in _objects(text) if "program" in o]
    repeated = sorted({k for o in found for k in _repeated_keys(o)})
    if repeated:
        raise ReplyError(DUPLICATE_FIELD, f"field(s) given more than once: {', '.join(repeated)}")
    candidates = {json.dumps(o, sort_keys=True): o for o in found}
    if len(candidates) > 1:
        raise ReplyError(SEVERAL_OBJECTS, f"the reply holds {len(candidates)} different objects "
                                          "with a program field")
    if not candidates:
        raise _no_object(text)
    return next(iter(candidates.values()))


def _string(record: Mapping[str, Any], name: str, non_empty: bool) -> str:
    value = record[name]
    if not isinstance(value, str) or (non_empty and not value.strip()):
        kind = "a non-empty string" if non_empty else "a string"
        raise ReplyError(WRONG_FIELD_TYPE, f'"{name}" must be {kind}, not {value!r:.60}')
    return value


def _tags(value: Any) -> dict[str, str]:
    if not isinstance(value, dict) or set(value) != set(TAG_VALUES):
        raise ReplyError(BAD_TAGS, f'"tags" must be an object with exactly the fields '
                                   f"{sorted(TAG_VALUES)}")
    for name, allowed in TAG_VALUES.items():
        if value[name] not in allowed:
            raise ReplyError(BAD_TAGS, f'tag "{name}" must be one of {allowed}, '
                                       f"not {value[name]!r:.60}")
    return dict(value)


def _encodable(text: str) -> bool:
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


def check_reply_object(record: Mapping[str, Any], assigned_type: str) -> dict[str, Any]:
    """The fields of a reply object, checked; ``ReplyError`` names the first fault."""
    missing = [k for k in REPLY_FIELDS if k not in record]
    if missing:
        raise ReplyError(MISSING_FIELD, f"missing field(s) {', '.join(missing)}")
    unknown = sorted(k for k in record if k not in REPLY_FIELDS)
    if unknown:
        raise ReplyError(UNKNOWN_FIELD, f"unknown field(s) {', '.join(unknown)}")
    if not isinstance(record["program"], str) or not record["program"].strip():
        raise ReplyError(PROGRAM_NOT_STRING, f'"program" must be a non-empty string, not '
                                             f"{type(record['program']).__name__}")
    out = {"program": record["program"], "witness": _string(record, "witness", True),
           "correct_output": _string(record, "correct_output", False),
           "program_output": _string(record, "program_output", False),
           "why_unnoticed": _string(record, "why_unnoticed", True),
           "tags": _tags(record["tags"])}
    claimed = _string(record, "type", True)
    bad = sorted(n for n, v in (*out.items(), *out["tags"].items(), ("type", claimed))
                 if isinstance(v, str) and not _encodable(v))
    if bad:
        raise ReplyError(BAD_UNICODE, f"field(s) {', '.join(bad)} hold a character that is "
                                      "not valid Unicode text (a lone surrogate, as half an emoji)")
    if claimed not in TYPES:
        raise ReplyError(UNKNOWN_TYPE, f'"type" must be one of {TYPES}, not {claimed!r:.60}')
    if claimed != assigned_type:
        raise ReplyError(TYPE_MISMATCH, f'"type" is {claimed}, but the task asked for '
                                        f"{assigned_type}")
    return out


def parse_reply(text: str, packet: Packet, item: Item, writer_model: str) -> ParsedTry | Malformed:
    """A writer's reply to ``packet`` as a try, or a malformed outcome (never an exception)."""
    if packet.item_id != item.item_id:
        raise WriterError(f"packet {packet.packet_id} is not for item {item.item_id}")
    try:
        fields = check_reply_object(extract_reply_object(text), item.assigned_type)
    except ReplyError as err:
        return Malformed(packet.packet_id, item.item_id, packet.try_number, item.writer_kind,
                         writer_model, err.reason, err.detail, sha256_text(text), text)
    tags = {**fields["tags"], WRITER_KIND_TAG: item.writer_kind}
    attempt = parse_try({"item_id": item.item_id, "problem_id": item.problem_id,
                         "substrate_id": item.substrate_id, "substrate": item.substrate,
                         "program": fields["program"], "witness": fields["witness"],
                         "assigned_type": item.assigned_type, "persona": item.persona,
                         "writer_model": writer_model, "try_number": packet.try_number,
                         "tags": tags}, packet.packet_id)
    meta = TryMeta(attempt.try_id, packet.packet_id, packet.packet_sha256, sha256_text(text),
                   fields["correct_output"], fields["program_output"], fields["why_unnoticed"])
    return ParsedTry(attempt, meta)


# ---------------------------------------------------------------- item state

def previous_try_text(attempt: WrittenTry) -> str:
    return (f"Program:\n```python\n{attempt.program.rstrip(chr(10))}\n```\n\n"
            f"Secret input:\n```\n{clip(attempt.witness).rstrip(chr(10))}\n```")


def tail(text: str, limit: int) -> str:
    """The last ``limit`` characters, with a note when the start is left out."""
    if len(text) <= limit:
        return text
    return f"[cut: the first {len(text) - limit} of {len(text)} characters are left out]\n" \
           f"{text[-limit:]}"


def malformed_feedback(found: Malformed) -> str:
    if found.reason == TRUNCATED_REPLY:
        return ("Your reply was cut off at the length limit before it ended, so its JSON object "
                "could not be read. Write shorter steps this time and end your reply with exactly "
                "one JSON object that has the fields described above.")
    if found.reason == REQUEST_REJECTED:
        return (f"The service refused the request of your previous try ({found.detail}), so no "
                "reply arrived. Write the try again.")
    return (f"Your reply could not be read ({found.reason}): {found.detail}. End your reply with "
            "exactly one JSON object that has the fields described above.")


def _history(item: Item, tries: Sequence[WrittenTry],
             malformed: Sequence[Malformed]) -> dict[int, WrittenTry | Malformed]:
    out: dict[int, WrittenTry | Malformed] = {}
    for entry in (*tries, *malformed):
        if entry.item_id != item.item_id:
            raise WriterError(f"{entry.try_id} is not a try of item {item.item_id}")
        if entry.try_number in out:
            raise WriterError(f"item {item.item_id}: try {entry.try_number} is recorded twice")
        out[entry.try_number] = entry
    if sorted(out) != list(range(1, len(out) + 1)):
        raise WriterError(f"item {item.item_id}: a gap in the try numbers {sorted(out)}")
    return out


def _after(item: Item, state: ItemState, number: int, last: int) -> ItemState:
    if number != last:
        raise WriterError(f"item {item.item_id}: try {number + 1} after try {number} left it "
                          f"{state.status} ({state.reason})")
    return state


def _verdict_state(item: Item, attempt: WrittenTry,
                   verdict: Verdict | None) -> ItemState:
    def done(status: str, reason: str) -> ItemState:
        return ItemState(item.item_id, status, None, None, None, reason)

    if verdict is None:
        return done(PENDING, AWAITING_VERDICT)
    if verdict.content_hash != attempt.content_hash:
        raise WriterError(f"{attempt.try_id}: the verdict is for another content of the try")
    if verdict.accepted:
        return done(CLOSED, ACCEPTED)
    if verdict.failure_reason == CHECK_ERROR:
        return done(PENDING, CHECK_ERROR)
    if verdict.final:
        return done(CLOSED, f"{verdict.first_failure}:{verdict.failure_reason}")
    if attempt.try_number >= MAX_TRIES:
        return done(CLOSED, OUT_OF_TRIES)
    if verdict.feedback is None:
        raise WriterError(f"{attempt.try_id}: the verdict is open and no check error, but has no "
                          "feedback; the checker or its verdict file is broken")
    return ItemState(item.item_id, OPEN, attempt.try_number + 1, verdict.feedback,
                     previous_try_text(attempt), None)


def item_state(item: Item, tries: Sequence[WrittenTry], malformed: Sequence[Malformed],
               verdicts: Mapping[str, Verdict]) -> ItemState:
    """Where an item stands after its tries, malformed replies and verdicts (module text)."""
    history = _history(item, tries, malformed)
    state = ItemState(item.item_id, OPEN, 1, None, None, None)
    for number in sorted(history):
        entry = history[number]
        if isinstance(entry, Malformed):
            state = (ItemState(item.item_id, CLOSED, None, None, None, OUT_OF_TRIES)
                     if number >= MAX_TRIES else
                     ItemState(item.item_id, OPEN, number + 1, malformed_feedback(entry),
                               f"Reply:\n{tail(entry.reply, PREVIOUS_REPLY_CHARS)}", None))
        else:
            state = _verdict_state(item, entry, verdicts.get(entry.try_id))
        if state.status != OPEN:
            return _after(item, state, number, len(history))
    return state


def malformed_verdict(found: Malformed, item: Item) -> Verdict:
    """A verdict with no checks that records a malformed reply's used try (module text)."""
    if found.item_id != item.item_id:
        raise WriterError(f"{found.try_id} is not a try of item {item.item_id}")
    return Verdict(found.try_id, item.item_id, item.problem_id, found.reply_sha256,
                   item.substrate_id, sha256_text(item.substrate), item.assigned_type,
                   item.persona, found.writer_model, found.try_number, False,
                   found.try_number >= MAX_TRIES, None, MALFORMED_REASON, None, (), None, None,
                   None)
