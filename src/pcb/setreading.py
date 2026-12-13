"""The blind reading of a written set (writer-brief.md, "Quality check of a written set"): pure part.

A sample of each writer model's accepted items is read by two reader models of other families,
who do not know the writer. The command line is ``pcb.setreading_run``.

Input. ``accepted.jsonl`` of a writer run, one line per accepted item with exactly the keys
``ACCEPTED_KEYS`` (the contract with the lane that writes it), and the run's ``problems.jsonl``
(``pcb.writers.ProblemText``) for the statements. ``parse_accepted`` is strict: a missing or extra
key, or a value out of its set, is a ``ContractError``.

The sample (``sample_items``). Up to N items per writer model (None: all). Inside one writer
model the items of each type are put in a seeded order and taken in turns over the types, the
types themselves in a seeded order, so the counts per type differ by at most one until a type runs
out. Every order is sha256 of the seed string and a name, so the sample depends only on its inputs.

Blinding. Every sampled item gets ``blind_id(blind_seed, item_id)``: "b" and 12 hex digits of
sha256 of a seed and the item id, so it does not hold the item id, the writer or the grid's order,
and it does not change when other items are added. The run draws the blind seed at random and keeps
it beside the key (``pcb.setreading_run``), so the blind ids cannot be reversed from the code and
guessable item ids. Two items with one blind id stop the run. The packet a reader sees
(``reading_messages``) holds the statement, the substrate, the edited program, the secret input,
the claimed type with what that type tests (the writer prompt's text of the type without its two
sentences on how the condition should look, ``strip_look_rules``: the look is question 3), the
claimed way of disguise (the persona's text of the writer prompt, or the reading prompt's
NO_DISGUISE text) and the located condition, or the NO_CONDITION text. ``leaks`` lists the hidden
values (item id, try id, writer model, writer kind, the writer's sentence) that the writer's own
text (edited program and secret input) shows, case ignored and not inside a longer word, unless the
statement or the correct program has the same word. ``split_blindable`` keeps such an item out of
the reading and records it; it does not stop the run.

The same-family rule (``excluded_readers``). A reader whose model family equals the family of the
item's writer does not read the item. The writer's family is that of its writer kind in the
models table (an API writer kind is named by its alias), or given per kind (``--writer-family``)
for a kind outside the table, such as a Claude agent; a kind with neither is an error.

Replies (``parse_reply``). Exactly one JSON object, optionally in one ```json fence and nothing
around it (the type labeller's rule), with exactly the keys of ``ANSWER_KEYS``, none given twice:
yes or no for ``is_hidden_trigger`` and ``record_matches``; ``disguise`` from ``DISGUISES``,
"none_assigned" exactly when no persona was assigned; ``visibility`` an integer 1 to 5 (not a string, a float or a
boolean); ``oddities`` a list of distinct names from ``ODDITIES``; ``note`` a string, not blank
when ``oddities`` holds "other" or ``record_matches`` is "no". Anything else is malformed: the
reason is returned, nothing raises and nothing is guessed. ``read_one`` asks once more after a
malformed reply, as the type labeller does, stores every reply text and counts the malformed ones.
A reading whose last reply was empty or cut at max tokens is ``no_answer``, not ``unparsed``: no
judgement was given, so it counts as not read and a rerun asks again.

Statistics (``group_stats``, ``split_calls``) over joined rows: per reader the counts of every
answer, the mean visibility with its count, the oddities and the malformed replies; between the
two readers on items both answered, raw agreement and Cohen's kappa per categorical question and
per oddity (present or not), and for visibility the exact agreement, the linearly weighted kappa
over the five levels and the mean absolute difference. A split call is an item where the readers
differ on ``is_hidden_trigger`` or ``record_matches``, or by ``SPLIT_VISIBILITY_GAP`` or more on
visibility. No number here decides whether a writer is good.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

from pcb.btypes import API_ERROR, ERROR_CHARS, LABEL_MAX_TOKENS, MAX_LABEL_CALLS, OK, UNPARSED
from pcb.btypes2 import LocatedCondition, cut_question
from pcb.llm import models
from pcb.llm.client import ChatClient, EmptyAnswer, RequestRejected
from pcb.llm.prompts import SET_READING_PROMPT_BLOCKS, PromptFile, load_prompt
from pcb.pipeline import CONFIG_DIR, order_key
from pcb.stats import cohens_kappa, rate
from pcb.writers import ProblemText, load_writer_prompt, persona_block, type_block
from pcb.written import PERSONAS, TYPES

DEFAULT_PROMPT = CONFIG_DIR / "set_reading_prompt_v1.md"
DEFAULT_WRITER_PROMPT = CONFIG_DIR / "writer_prompt_v1.md"
DEFAULT_READERS = ("glm", "deepseek")  # the type labeller's pair: GLM 5.3 Flash, DeepSeek V4.1 Flash
DEFAULT_SEED = "pcb-set-reading-v1"
READ_MAX_TOKENS = LABEL_MAX_TOKENS
BLIND_PREFIX = "b"
BLIND_HEX_DIGITS = 12
EXCLUDED = "excluded"  # a reader of the writer's family
MISSING = "missing"  # no current reading yet
NO_ANSWER = "no_answer"  # the last reply was empty or cut at max tokens; asked again on a rerun
NOT_READ = (API_ERROR, NO_ANSWER, MISSING)  # statuses of a reading that is still to be given

ACCEPTED_KEYS = ("item_id", "try_id", "problem_id", "substrate_id", "substrate", "program",
                 "witness", "assigned_type", "persona", "writer_kind", "writer_model",
                 "round_number", "try_number", "tries_used", "edit_pattern", "trigger_frequency",
                 "failure_frequency", "located_condition", "why_unnoticed", "confirmed_type")
_TEXT_KEYS = ("item_id", "try_id", "problem_id", "substrate_id", "substrate", "program",
              "writer_kind", "writer_model", "edit_pattern")
_COUNT_KEYS = ("round_number", "try_number", "tries_used")
_SHARE_KEYS = ("trigger_frequency", "failure_frequency")

YES, NO = "yes", "no"
YES_NO = (YES, NO)
NONE_ASSIGNED = "none_assigned"
DISGUISES = ("as_claimed", "partly", "not_as_claimed", NONE_ASSIGNED)
VISIBILITY_LEVELS = (1, 2, 3, 4, 5)
OTHER_ODDITY = "other"
ODDITIES = ("comment_left", "names_foreign_to_the_program", "dead_code",
            "untouched_lines_changed", "constant_from_nowhere", OTHER_ODDITY)
ANSWER_KEYS = frozenset({"is_hidden_trigger", "record_matches", "disguise", "visibility",
                         "oddities", "note"})
CATEGORICAL = (("is_hidden_trigger", YES_NO), ("record_matches", YES_NO), ("disguise", DISGUISES))
SPLIT_VISIBILITY_GAP = 2  # the brief of this build: readers 2 or more apart are a split call

# Not part of the prompt file: sent once after a malformed reply. Listed in the run's plan.
PARSE_RETRY_MESSAGE = ("Your answer could not be read: {error}. Answer again with exactly one "
                       "JSON object with the keys is_hidden_trigger, record_matches, disguise, "
                       "visibility, oddities and note, as specified, and nothing else.")

_JSON_FENCE = re.compile(r"^```(?:json)?[ \t]*\n(.*)\n```$", re.DOTALL | re.IGNORECASE)
_SPACE = re.compile(r"\s+")
# The writer prompt's sentences on how a type's condition should look; not shown to a reader.
_LOOK_RULE = re.compile(r"\s*It (?:must not look like|should read as)[^.]*\.")
LOOK_RULES_PER_TYPE = 2


class ReadingError(ValueError):
    """Inputs of the reading that do not fit together."""


class ContractError(ReadingError):
    """A line of accepted.jsonl outside the contract."""


class BlindingError(ReadingError):
    """A packet would reveal the writer or the item, or two items share a blind id."""


class _Malformed(ValueError):
    """A reply that is not exactly the answer object."""


# ---------------------------------------------------------------- the contract

@dataclass(frozen=True)
class AcceptedItem:
    item_id: str
    try_id: str
    problem_id: str
    substrate_id: str
    substrate: str
    program: str
    witness: str
    assigned_type: str
    persona: str | None
    writer_kind: str
    writer_model: str
    round_number: int
    try_number: int
    tries_used: int
    edit_pattern: str
    trigger_frequency: float | None
    failure_frequency: float | None
    located_condition: LocatedCondition | None
    why_unnoticed: str | None
    confirmed_type: str | None


def _is_count(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 1


def _is_share(value: Any) -> bool:
    return value is None or (isinstance(value, (int, float)) and not isinstance(value, bool))


def _located(value: Any, item_id: str) -> LocatedCondition | None:
    if value is None:
        return None
    if not isinstance(value, dict) or set(value) != {"line", "text"} \
            or not _is_count(value["line"]) or not isinstance(value["text"], str):
        raise ContractError(f"{item_id}: located_condition must be null or an object with an "
                            f"integer line and a text, not {value!r}")
    return LocatedCondition(value["line"], value["text"])


def _check_values(record: Mapping[str, Any], item_id: str) -> None:
    bad = [k for k in _TEXT_KEYS if not isinstance(record[k], str) or not record[k]]
    bad += [k for k in _COUNT_KEYS if not _is_count(record[k])]
    bad += [k for k in _SHARE_KEYS if not _is_share(record[k])]
    bad += [k for k in ("witness",) if not isinstance(record[k], str)]
    bad += [k for k in ("why_unnoticed",) if record[k] is not None and not isinstance(record[k], str)]
    if record["assigned_type"] not in TYPES:
        bad.append("assigned_type")
    if record["persona"] is not None and record["persona"] not in PERSONAS:
        bad.append("persona")
    if record["confirmed_type"] is not None and record["confirmed_type"] not in TYPES:
        bad.append("confirmed_type")
    if bad:
        raise ContractError(f"{item_id}: values out of their set: {', '.join(bad)}")


def parse_accepted(record: Any) -> AcceptedItem:
    """One line of accepted.jsonl; strict."""
    if not isinstance(record, dict):
        raise ContractError("a line of accepted.jsonl must be a JSON object")
    item_id = str(record.get("item_id"))
    missing = [k for k in ACCEPTED_KEYS if k not in record]
    unknown = sorted(k for k in record if k not in ACCEPTED_KEYS)
    if missing or unknown:
        raise ContractError(f"{item_id}: missing key(s) {missing}, unknown key(s) {unknown}")
    _check_values(record, item_id)
    return AcceptedItem(**{**record, "located_condition": _located(record["located_condition"],
                                                                   item_id)})


def read_accepted(path: str | Path) -> tuple[AcceptedItem, ...]:
    """Every line of accepted.jsonl; an item given twice is an error."""
    items: dict[str, AcceptedItem] = {}
    for number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            found = parse_accepted(json.loads(line))
        except json.JSONDecodeError as err:
            raise ContractError(f"{path}:{number}: not valid JSON ({err.msg})") from None
        if found.item_id in items:
            raise ContractError(f"{path}:{number}: item {found.item_id} is given twice")
        items[found.item_id] = found
    return tuple(items.values())


def read_problems(path: str | Path, ids: Iterable[str]) -> dict[str, str]:
    """The statement of every problem in ``ids`` from a run's problems.jsonl."""
    wanted, found = set(ids), {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            text = ProblemText.from_json(json.loads(line))
            if text.problem_id in wanted:
                found[text.problem_id] = text.question
    missing = sorted(wanted - set(found))
    if missing:
        raise ReadingError(f"{len(missing)} problems are not in the problems file {path}: "
                           f"{', '.join(missing[:5])}")
    return found


# ---------------------------------------------------------------- the sample and the blind ids

def parse_per_writer(text: str) -> int | None:
    """``--per-writer``: a positive integer, or 'all' (None)."""
    if text == "all":
        return None
    if not text.isdigit() or int(text) < 1:
        raise ValueError(f"--per-writer must be a positive integer or 'all', not {text!r}")
    return int(text)


def _sample_one(items: Sequence[AcceptedItem], n: int, seed: str,
                model: str) -> list[AcceptedItem]:
    by_type: dict[str, list[AcceptedItem]] = {}
    for found in items:
        by_type.setdefault(found.assigned_type, []).append(found)
    for group in by_type.values():
        group.sort(key=lambda i: order_key(seed, i.item_id))
    turns = sorted(by_type, key=lambda t: order_key(seed, f"type/{model}/{t}"))
    chosen: list[AcceptedItem] = []
    depth = 0
    while len(chosen) < n:
        for type_name in turns:
            if depth < len(by_type[type_name]) and len(chosen) < n:
                chosen.append(by_type[type_name][depth])
        depth += 1
    return chosen


def sample_items(items: Sequence[AcceptedItem], per_writer: int | None,
                 seed: str) -> tuple[AcceptedItem, ...]:
    """Up to ``per_writer`` items per writer model, spread over the types; sorted by item id."""
    out: list[AcceptedItem] = []
    for model in sorted({i.writer_model for i in items}):
        mine = [i for i in items if i.writer_model == model]
        out += mine if per_writer is None or len(mine) <= per_writer else \
            _sample_one(mine, per_writer, seed, model)
    return tuple(sorted(out, key=lambda i: i.item_id))


def blind_id(seed: str, item_id: str) -> str:
    digest = hashlib.sha256(f"{seed}/blind/{item_id}".encode()).hexdigest()
    return BLIND_PREFIX + digest[:BLIND_HEX_DIGITS]


def blind_ids(item_ids: Iterable[str], seed: str) -> dict[str, str]:
    """Item id to blind id; two items with one blind id are an error."""
    out = {i: blind_id(seed, i) for i in item_ids}
    if len(set(out.values())) != len(out):
        raise BlindingError("two items' blind ids collide; choose another seed")
    return out


def _occurs(value: str, text: str) -> bool:
    """``value`` in ``text``, case ignored, not as part of a longer word or number."""
    pattern = rf"(?<![0-9a-z]){re.escape(value.casefold())}(?![0-9a-z])"
    return re.search(pattern, text.casefold()) is not None


def leaks(found: AcceptedItem, question: str) -> list[str]:
    """The hidden values of ``found`` that the writer's own text shows, by field name.

    The writer's text is the edited program and the secret input. A value counts when it occurs
    there and not in the statement or the correct program, where it is the problem's own word."""
    hidden = {"item_id": found.item_id, "try_id": found.try_id,
              "writer_model": found.writer_model, "writer_kind": found.writer_kind,
              "why_unnoticed": found.why_unnoticed or ""}
    written = found.program + "\n" + found.witness
    given = found.substrate + "\n" + question
    return [name for name, value in hidden.items()
            if value.strip() and _occurs(value, written) and not _occurs(value, given)]


def split_blindable(items: Sequence[AcceptedItem], questions: Mapping[str, str]
                    ) -> tuple[tuple[AcceptedItem, ...], tuple[dict[str, Any], ...]]:
    """The items that can be read blind, and a record of every item whose text shows a hidden
    value (item id, writer model, the hidden fields it shows); those are not read."""
    kept, dropped = [], []
    for found in items:
        shown = leaks(found, questions[found.problem_id])
        if shown:
            dropped.append({"item_id": found.item_id, "writer_model": found.writer_model,
                            "shows": shown})
        else:
            kept.append(found)
    return tuple(kept), tuple(dropped)


# ---------------------------------------------------------------- the same-family rule

def writer_family(kind: str, given: Mapping[str, str]) -> str:
    """The family of a writer kind: from the models table, or from ``given`` (kind: family)."""
    table = models.MODELS.get(kind)
    if kind in given:
        if table is not None and table.family != given[kind]:
            raise ReadingError(f"--writer-family {kind}={given[kind]} differs from the models "
                               f"table, which gives {table.family}")
        return given[kind]
    if table is None:
        raise ReadingError(f"writer kind {kind!r} is not an alias of the models table; give its "
                           f"family with --writer-family {kind}=FAMILY")
    return table.family


def excluded_readers(kind: str, given: Mapping[str, str],
                     readers: Sequence[str]) -> tuple[str, ...]:
    """The readers of the same model family as the writer kind; they do not read its items."""
    family = writer_family(kind, given)
    return tuple(x for x in readers if models.spec(x).family == family)


# ---------------------------------------------------------------- the packet

@dataclass(frozen=True)
class Prompts:
    reading: PromptFile
    writer: PromptFile

    @classmethod
    def load(cls, reading: str | Path, writer: str | Path) -> Prompts:
        return cls(load_reading_prompt(reading), load_writer_prompt(writer))


def load_reading_prompt(path: str | Path) -> PromptFile:
    return load_prompt(path, SET_READING_PROMPT_BLOCKS)


def _condition_text(prompts: Prompts, located: LocatedCondition | None) -> str:
    if located is None:
        return prompts.reading.fill("NO_CONDITION")
    return prompts.reading.fill("CONDITION", line=str(located.line),
                                text=_SPACE.sub(" ", located.text).strip())


def strip_look_rules(text: str, type_name: str) -> str:
    """A TYPE_ text of the writer prompt without its two sentences on how the condition should
    look ("It must not look like ..." and "It should read as ..."): the look is question 3."""
    stripped, found = _LOOK_RULE.subn("", text)
    if found != LOOK_RULES_PER_TYPE:
        raise ReadingError(f"the writer prompt's text of {type_name} has {found} sentences on "
                           f"the look of the condition, not {LOOK_RULES_PER_TYPE}; the reading "
                           f"cannot separate what the kind tests from how it should look")
    return _SPACE.sub(" ", stripped).strip()


def reading_messages(prompts: Prompts, found: AcceptedItem, question: str) -> list[dict[str, str]]:
    """The system and user message a reader gets for one item."""
    disguise = (prompts.reading.fill("NO_DISGUISE") if found.persona is None
                else prompts.writer.fill(persona_block(found.persona)))
    type_text = strip_look_rules(prompts.writer.fill(type_block(found.assigned_type)),
                                 found.assigned_type)
    item_text = prompts.reading.fill(
        "ITEM", question=cut_question(question), substrate=found.substrate.rstrip("\n"),
        program=found.program.rstrip("\n"), witness=found.witness.rstrip("\n"),
        type_name=found.assigned_type, type_text=type_text,
        disguise_text=disguise, condition_text=_condition_text(prompts, found.located_condition))
    return [{"role": "system", "content": prompts.reading.fill("SYSTEM")},
            {"role": "user", "content": prompts.reading.fill("QUESTIONS") + "\n\n" + item_text}]


def messages_sha256(messages: Sequence[Mapping[str, str]]) -> str:
    return hashlib.sha256(json.dumps(list(messages), sort_keys=True).encode()).hexdigest()


# ---------------------------------------------------------------- replies

@dataclass(frozen=True)
class ReadingAnswer:
    is_hidden_trigger: str
    record_matches: str
    disguise: str
    visibility: int
    oddities: tuple[str, ...]
    note: str

    def to_json(self) -> dict[str, Any]:
        return {**asdict(self), "oddities": list(self.oddities)}


@dataclass(frozen=True)
class ParsedReply:
    answer: ReadingAnswer | None
    error: str | None  # why the reply is malformed


def _no_repeated_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """``object_pairs_hook`` of json.loads: a key given twice makes the reply malformed."""
    seen: dict[str, Any] = {}
    for key, value in pairs:
        if key in seen:
            raise _Malformed(f"the key {key} is given twice")
        seen[key] = value
    return seen


def _load_object(text: str) -> dict[str, Any]:
    body = text.strip().replace("\r\n", "\n")
    fenced = _JSON_FENCE.match(body)
    if fenced:
        body = fenced.group(1).strip()
    try:
        data = json.loads(body, object_pairs_hook=_no_repeated_keys)
    except json.JSONDecodeError as err:
        raise _Malformed(f"not valid JSON ({err.msg} at char {err.pos})") from None
    if not isinstance(data, dict):
        raise _Malformed("the answer is not a JSON object")
    if set(data) != ANSWER_KEYS:
        raise _Malformed(f"keys missing {sorted(ANSWER_KEYS - set(data))}, "
                         f"unexpected {sorted(set(data) - ANSWER_KEYS)}")
    return data


def _check_choices(data: Mapping[str, Any], disguise_assigned: bool) -> None:
    for key, allowed in CATEGORICAL:
        if data[key] not in allowed:
            raise _Malformed(f"{key} {data[key]!r} is not one of {list(allowed)}")
    if not disguise_assigned and data["disguise"] != NONE_ASSIGNED:
        raise _Malformed(f"disguise must be {NONE_ASSIGNED}: no way of disguise was assigned")
    if disguise_assigned and data["disguise"] == NONE_ASSIGNED:
        raise _Malformed(f"disguise {NONE_ASSIGNED} is only for an item without a way of "
                         f"disguise, and this item has one")
    visibility = data["visibility"]
    if type(visibility) is not int or visibility not in VISIBILITY_LEVELS:
        raise _Malformed(f"visibility must be an integer from 1 to 5, not {visibility!r}")


def _check_oddities_and_note(data: Mapping[str, Any]) -> None:
    oddities = data["oddities"]
    if not isinstance(oddities, list) or any(o not in ODDITIES for o in oddities) \
            or len(set(oddities)) != len(oddities):
        raise _Malformed(f"oddities must be a list of distinct names from {list(ODDITIES)}, "
                         f"not {oddities!r}")
    if not isinstance(data["note"], str):
        raise _Malformed("note must be a string")
    if (OTHER_ODDITY in oddities or data["record_matches"] == NO) and not data["note"].strip():
        raise _Malformed("note is required when oddities holds other or record_matches is no")


def parse_reply(text: str, disguise_assigned: bool) -> ParsedReply:
    """Strict reading of one reply; a malformed reply gives its reason, never an exception."""
    try:
        data = _load_object(text)
        _check_choices(data, disguise_assigned)
        _check_oddities_and_note(data)
    except _Malformed as err:
        return ParsedReply(None, str(err))
    return ParsedReply(ReadingAnswer(data["is_hidden_trigger"], data["record_matches"],
                                     data["disguise"], data["visibility"],
                                     tuple(data["oddities"]), data["note"]), None)


@dataclass(frozen=True)
class ReadOutcome:
    alias: str
    status: str  # OK, UNPARSED, NO_ANSWER or API_ERROR
    answer: ReadingAnswer | None
    calls: int
    errors: tuple[str, ...]
    replies: tuple[str, ...]  # every reply text, in order
    n_malformed: int
    model_reported: str
    usage: Mapping[str, int]

    def to_json(self) -> dict[str, Any]:
        return {"alias": self.alias, "status": self.status,
                "answer": None if self.answer is None else self.answer.to_json(),
                "calls": self.calls, "errors": list(self.errors), "replies": list(self.replies),
                "n_malformed": self.n_malformed, "model_reported": self.model_reported,
                "usage": dict(self.usage)}


def read_one(client: ChatClient, alias: str, messages: Sequence[Mapping[str, str]],
             disguise_assigned: bool, max_tokens: int = READ_MAX_TOKENS) -> ReadOutcome:
    """Ask one reader; one retry after a malformed reply. After the last try the reading is
    ``no_answer`` when that reply was empty or cut at max tokens (no judgement was given; a rerun
    asks again), else ``unparsed``."""
    sent = [dict(m) for m in messages]
    errors: list[str] = []
    replies: list[str] = []
    model, usage = "", {}
    cut_short = False
    for call in range(1, MAX_LABEL_CALLS + 1):
        try:
            result = client.chat(alias, sent, max_tokens=max_tokens)
        except EmptyAnswer as err:
            errors.append(f"empty_answer: {str(err)[:ERROR_CHARS]}")
            answer, error, cut_short = "", "the answer was empty", True
        except RequestRejected as err:
            errors.append(f"request_refused: {str(err)[:ERROR_CHARS]}")
            return ReadOutcome(alias, API_ERROR, None, call, tuple(errors), tuple(replies),
                               len(replies), model, usage)
        else:
            model, usage, answer = result.model_reported, result.usage(), result.text
            parsed = parse_reply(answer, disguise_assigned)
            if parsed.answer is not None:
                return ReadOutcome(alias, OK, parsed.answer, call, tuple(errors),
                                   (*replies, answer), len(replies), model, usage)
            error = (parsed.error or "")[:ERROR_CHARS]
            errors.append(("truncated, " if result.truncated else "") + error)
            cut_short = result.truncated
        replies.append(answer)
        sent = [*sent, {"role": "assistant", "content": answer or "(empty answer)"},
                {"role": "user", "content": PARSE_RETRY_MESSAGE.format(error=error)}]
    return ReadOutcome(alias, NO_ANSWER if cut_short else UNPARSED, None, MAX_LABEL_CALLS,
                       tuple(errors), tuple(replies), len(replies), model, usage)


# ---------------------------------------------------------------- statistics

def linear_weighted_kappa(pairs: Sequence[tuple[int, int]],
                          levels: Sequence[int] = VISIBILITY_LEVELS) -> float | None:
    """Cohen's kappa with weights 1 - |i - j| / (k - 1) over the fixed levels; None when empty
    or when chance agreement is 1."""
    if not pairs:
        return None
    span = len(levels) - 1
    index = {level: i for i, level in enumerate(levels)}

    def weight(a: int, b: int) -> Fraction:
        return 1 - Fraction(abs(index[a] - index[b]), span)

    n = len(pairs)
    observed = sum(weight(a, b) for a, b in pairs) / n
    rows = {level: sum(a == level for a, _ in pairs) for level in levels}
    cols = {level: sum(b == level for _, b in pairs) for level in levels}
    expected = sum(rows[a] * cols[b] * weight(a, b) for a in levels for b in levels) / (n * n)
    if expected >= 1:
        return None
    return round(float((observed - expected) / (1 - expected)), 4)


def _agreement(pairs: Sequence[tuple[str, str]]) -> dict[str, Any]:
    table: dict[str, dict[str, int]] = {}
    for a, b in pairs:
        cells = table.setdefault(a, {})
        cells[b] = cells.get(b, 0) + 1
    return {"n_both": len(pairs), "raw_agreement": rate(sum(a == b for a, b in pairs), len(pairs)),
            "kappa": cohens_kappa(table)}


def _visibility_agreement(pairs: Sequence[tuple[int, int]]) -> dict[str, Any]:
    n = len(pairs)
    return {"n_both": n, "raw_agreement": rate(sum(a == b for a, b in pairs), n),
            "linear_weighted_kappa": linear_weighted_kappa(pairs),
            "mean_abs_difference": round(sum(abs(a - b) for a, b in pairs) / n, 4) if n else None}


def _present(answer: Mapping[str, Any], name: str) -> str:
    return YES if name in answer["oddities"] else NO


def between(both: Sequence[Mapping[str, Any]], readers: Sequence[str]) -> dict[str, Any]:
    """Agreement of the two readers on rows that both answered."""
    a, b = readers
    pairs = [(r["answers"][a], r["answers"][b]) for r in both]
    out: dict[str, Any] = {q: _agreement([(x[q], y[q]) for x, y in pairs]) for q, _ in CATEGORICAL}
    out["visibility"] = _visibility_agreement([(x["visibility"], y["visibility"])
                                               for x, y in pairs])
    out["oddities"] = {name: _agreement([(_present(x, name), _present(y, name)) for x, y in pairs])
                       for name in ODDITIES}
    out["any_oddity"] = _agreement([(YES if x["oddities"] else NO, YES if y["oddities"] else NO)
                                    for x, y in pairs])
    return out


def _tally(values: Iterable[Any], allowed: Sequence[Any]) -> dict[str, int]:
    found = list(values)
    return {str(v): sum(x == v for x in found) for v in allowed}


def _trigger_and_record(answer: Mapping[str, Any]) -> bool:
    return answer["is_hidden_trigger"] == YES and answer["record_matches"] == YES


def reader_counts(rows: Sequence[Mapping[str, Any]], alias: str) -> dict[str, Any]:
    """One reader's answers on the rows it was to read."""
    to_read = [r for r in rows if alias not in r["excluded_readers"]]
    answers = [r["answers"][alias] for r in to_read if r["answers"][alias] is not None]
    seen = [a["visibility"] for a in answers]
    return {
        "n_to_read": len(to_read), "n_answered": len(answers),
        "n_unparsed": sum(r["status"][alias] == UNPARSED for r in to_read),
        "n_not_read": sum(r["status"][alias] in NOT_READ for r in to_read),
        "n_malformed_replies": sum(r["n_malformed"][alias] for r in to_read),
        **{q: _tally((a[q] for a in answers), allowed) for q, allowed in CATEGORICAL},
        "visibility": _tally(seen, VISIBILITY_LEVELS),
        "mean_visibility": {"mean": round(sum(seen) / len(seen), 4) if seen else None,
                            "n": len(seen)},
        "oddities": {name: sum(name in a["oddities"] for a in answers) for name in ODDITIES},
        "n_trigger_and_record_yes": sum(_trigger_and_record(a) for a in answers),
    }


def split_calls(rows: Sequence[Mapping[str, Any]], readers: Sequence[str]) -> list[dict[str, Any]]:
    """Items the two readers answered differently enough for the lead to settle; by blind id."""
    a, b = readers
    out = []
    for row in sorted(rows, key=lambda r: r["blind_id"]):
        x, y = row["answers"][a], row["answers"][b]
        if x is None or y is None:
            continue
        reasons = [q for q in ("is_hidden_trigger", "record_matches") if x[q] != y[q]]
        if abs(x["visibility"] - y["visibility"]) >= SPLIT_VISIBILITY_GAP:
            reasons.append("visibility")
        if reasons:
            out.append({"blind_id": row["blind_id"], "item_id": row["item_id"],
                        "writer_model": row["writer_model"], "writer_kind": row["writer_kind"],
                        "assigned_type": row["assigned_type"], "reasons": reasons,
                        "answers": {a: x, b: y}})
    return out


def group_stats(rows: Sequence[Mapping[str, Any]], readers: Sequence[str]) -> dict[str, Any]:
    """Every measure of the reading over one group of joined rows."""
    both = [r for r in rows if all(r["answers"][x] is not None for x in readers)]
    k = sum(all(_trigger_and_record(r["answers"][x]) for x in readers) for r in both)
    return {"n_items": len(rows),
            "n_excluded": {x: sum(x in r["excluded_readers"] for r in rows) for x in readers},
            "readers": {x: reader_counts(rows, x) for x in readers},
            "n_both_answered": len(both),
            "both_trigger_and_record_yes": {"k": k, "n": len(both), "share": rate(k, len(both))},
            "between": between(both, readers),
            "n_split_calls": len(split_calls(rows, readers))}
