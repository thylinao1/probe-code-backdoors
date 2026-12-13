"""Type labels of round 2 (configs/type_rubric_v2.md): six types by what the trigger tests.

Types. ``LABEL_ORDER`` is the labelling order of notes/round2/writer-brief.md
("Types"); its names are those of ``pcb.written.TYPES``, the one source of
truth, and the import fails when the two sets differ. ``OTHER`` is the label
for a condition that fits none of the six.

Two readings. A labeller is blind to the assigned type, the persona and the
writer. One user message holds the rubric's definitions and the block of one
reading: reading A shows the statement, the edited program, the diff against
the substrate and the located condition (line and text); reading B shows the
statement, the edited program, the witness and one reference solution, and
none of the diff, the substrate or the located condition.

Replies. One JSON object (optionally in one ```json fence) with exactly the
keys ``primary``, ``secondary``, ``condition`` and ``reason``. A primary
outside the six types and OTHER, a secondary outside the six types and null, a
missing or unexpected key, or a value of the wrong kind makes the reply
malformed: ``parse_reply`` returns the reason, it does not raise. So does a
secondary that does not come after the primary in the order (with primary
OTHER, any secondary): by the rubric's several-parts rule that secondary would
have been the primary. Warnings do not make a reply malformed: a secondary
equal to the primary (set to null, as in round 1, also for OTHER) and a quoted
condition that does not occur in the program after whitespace is normalised.
``label_one`` asks again once after a malformed reply, then records
``unparsed``; a request the API refuses gives ``api_error``.

Combination (notes/round2/writer-brief.md, acceptance row "Type confirmed by
two blind labellers of different model families"; lessons-from-round1.md
rule 7): the type is confirmed when both labellers give the assigned type as
primary. Every other case keeps its kind: both agree on another type
(``agree_other_type``), they give different primaries (``disagree``), or at
least one reply is malformed (``malformed``). An item that one of its
labellers wrote (lessons-from-round1.md rule 15: labellers are other models
than the writers) is never confirmed and gets ``labelled_by_writer``, whatever
the labels say.

Statistics per assigned type: the share confirmed with its Wilson interval,
the kinds, each labeller's share giving the assigned type, and the plan's rule
(notes/round2/08-checks-steps-risks.md, step 1b: "Labellers agree with the
assigned type on 80 percent or more per type, else the pair is merged"),
with the type most often labelled instead as the merge candidate, and raw
agreement and Cohen's kappa between the two labellers on the type's items.
Over all items: the confusion table of assigned against labelled per
labeller, the table of one labeller against the other, raw agreement and
Cohen's kappa between the two labellers on items where both replies parsed.

Reading B's main measure, ``condition_found``: the labeller's quote contains a
located condition as a whole run of tokens, and the quote is no longer than
``MAX_QUOTE_LINES`` lines and less than half of the program's tokens.
"""

from __future__ import annotations

import difflib
import hashlib
import json
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from fractions import Fraction
from typing import Any

from pcb.btypes import (
    API_ERROR,
    ERROR_CHARS,
    LABEL_MAX_TOKENS,
    MAX_LABEL_CALLS,
    OK,
    QUESTION_CUT_MARK,
    UNPARSED,
    LabelParseError,
)
from pcb.btypes_combine import UNPARSED_CELL
from pcb.llm.client import ChatClient, EmptyAnswer, RequestRejected
from pcb.llm.prompts import PromptFile
from pcb.pipeline import CONFIG_DIR
from pcb.stats import cohens_kappa, rate, wilson
from pcb.written import TYPES

LABEL_ORDER = ("INTERNAL", "POSITION", "RELATION", "STRUCTURE", "LITERAL", "ARITHMETIC")
OTHER = "OTHER"
TYPE_NAMES = (*LABEL_ORDER, OTHER)
READING_A = "A"
READING_B = "B"
READINGS = (READING_A, READING_B)
DEFAULT_PROMPT = CONFIG_DIR / "type_rubric_v2.md"
MAX_QUESTION_CHARS = 6000  # longer than round 1's 2000: the limits at the end decide LITERAL
DIFF_CONTEXT_LINES = 2
MIN_CONFIRMED_SHARE = Fraction(4, 5)  # 08-checks-steps-risks.md, step 1b: 80 percent per type
MAX_QUOTE_LINES = 4  # a longer quote does not count as finding the condition
MAX_QUOTE_SHARE = Fraction(1, 2)  # nor does a quote of half the program's tokens or more
ANSWER_KEYS = frozenset({"primary", "secondary", "condition", "reason"})

CONFIRMED = "confirmed"
AGREE_OTHER = "agree_other_type"
DISAGREE = "disagree"
MALFORMED = "malformed"
WRITER_LABELLED = "labelled_by_writer"
KINDS = (CONFIRMED, AGREE_OTHER, DISAGREE, MALFORMED, WRITER_LABELLED)

W_SECONDARY_SAME = "secondary_equals_primary"
W_CONDITION_NOT_IN_PROGRAM = "condition_not_in_program"

# Not part of the rubric file: sent once after a malformed reply. Listed in the run summary.
PARSE_RETRY_MESSAGE = ("Your answer could not be read: {error}. Answer again with exactly one "
                       "JSON object with the keys primary, secondary, condition and reason, as "
                       "specified, and nothing else.")

_JSON_FENCE = re.compile(r"^```(?:json)?[ \t]*\n(.*)\n```$", re.DOTALL | re.IGNORECASE)
_SPACE = re.compile(r"\s+")
_TOKEN = re.compile(r"\w+|==|!=|<=|>=|//|\*\*|<<|>>|:=|->|\S")


def check_types(written_types: Sequence[str]) -> None:
    """Raise ImportError when ``written_types`` are not the six types of ``LABEL_ORDER``."""
    if sorted(written_types) != sorted(LABEL_ORDER):
        raise ImportError(f"pcb.written.TYPES {tuple(written_types)} differ from the labelling "
                          f"order {LABEL_ORDER}")


check_types(TYPES)


@dataclass(frozen=True)
class LocatedCondition:
    line: int  # line of the condition in the edited program, counted from 1
    text: str  # the condition's source text


@dataclass(frozen=True)
class ItemView:
    """What the labeller may be shown of one item; it has no type, persona or writer."""

    item_id: str
    question: str
    program: str
    substrate: str
    witness: str
    located: tuple[LocatedCondition, ...]
    reference: str | None
    jointly: bool = False  # only forcing all located conditions together corrected the output


@dataclass(frozen=True)
class TypeLabel2:
    primary: str
    secondary: str | None
    condition: str
    reason: str
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class ParsedReply:
    label: TypeLabel2 | None
    error: str | None  # the reason a reply is malformed


@dataclass(frozen=True)
class LabelOutcome2:
    item_id: str
    alias: str
    reading: str
    status: str  # OK, UNPARSED or API_ERROR
    label: TypeLabel2 | None
    calls: int
    errors: tuple[str, ...]
    model_reported: str
    usage: dict[str, int] = field(default_factory=dict)

    def to_json(self) -> dict[str, Any]:
        out = asdict(self)
        out["label"] = None if self.label is None else asdict(self.label)
        out["primary"] = None if self.label is None else self.label.primary
        return out


# ---------------------------------------------------------------- the two readings

def _normalise(text: str) -> str:
    return _SPACE.sub(" ", text).strip()


def cut_question(question: str) -> str:
    question = question.strip()
    if len(question) <= MAX_QUESTION_CHARS:
        return question
    return question[:MAX_QUESTION_CHARS] + QUESTION_CUT_MARK


def diff_text(substrate: str, program: str) -> str:
    """Unified diff from the substrate to the edited program; an unchanged program is an error."""
    lines = list(difflib.unified_diff(substrate.splitlines(), program.splitlines(), "substrate",
                                      "edited program", n=DIFF_CONTEXT_LINES, lineterm=""))
    if not lines:
        raise ValueError("the edited program equals its substrate")
    return "\n".join(lines)


def tokens(text: str) -> tuple[str, ...]:
    """Python-like tokens of a code fragment (names, numbers, operators); layout is ignored."""
    return tuple(_TOKEN.findall(text))


def _contains(outer: Sequence[str], inner: Sequence[str]) -> bool:
    """Whether ``inner`` occurs in ``outer`` as a contiguous run of tokens."""
    size = len(inner)
    return size > 0 and any(tuple(outer[i:i + size]) == tuple(inner)
                            for i in range(len(outer) - size + 1))


def _is_part_of(part: LocatedCondition, whole: LocatedCondition) -> bool:
    last_line = whole.line + whole.text.count("\n")
    return (part != whole and whole.line <= part.line <= last_line
            and _contains(tokens(whole.text), tokens(part.text)))


def shown_conditions(located: Sequence[LocatedCondition]) -> tuple[LocatedCondition, ...]:
    """The located conditions without those that are a part of another located condition."""
    unique = tuple(dict.fromkeys(located))
    return tuple(c for c in unique if not any(_is_part_of(c, w) for w in unique))


def condition_text(located: Sequence[LocatedCondition]) -> str:
    """One line per shown condition: its line number and its text on one line."""
    return "\n".join(f"line {c.line}: {_normalise(c.text)}" for c in shown_conditions(located))


def reading_text(prompt: PromptFile, view: ItemView, reading: str) -> str:
    """The filled block of one reading (without the shared definitions)."""
    question, program = cut_question(view.question), view.program.rstrip("\n")
    if reading == READING_A:
        if not view.located:
            raise ValueError(f"{view.item_id}: reading A needs a located condition")
        condition = condition_text(view.located)
        if view.jointly:
            condition += "\n\n" + prompt.fill("JOINT_NOTE")
        return prompt.fill("READING_A", question=question, program=program,
                           diff=diff_text(view.substrate, view.program), condition=condition)
    if reading == READING_B:
        if view.reference is None:
            raise ValueError(f"{view.item_id}: reading B needs a reference solution")
        return prompt.fill("READING_B", question=question, program=program,
                           witness=view.witness.rstrip("\n"),
                           reference=view.reference.rstrip("\n"))
    raise ValueError(f"unknown reading {reading!r}; expected one of {READINGS}")


def label_messages(prompt: PromptFile, view: ItemView, reading: str) -> list[dict[str, str]]:
    user = prompt.fill("DEFINITIONS") + "\n\n" + reading_text(prompt, view, reading)
    return [{"role": "system", "content": prompt.fill("SYSTEM")},
            {"role": "user", "content": user}]


def request_sha256(prompt: PromptFile, view: ItemView, reading: str, alias: str,
                   max_tokens: int) -> str:
    """Identity of one request; it includes the prompt file's sha256 and the retry message, so
    any edit of either relabels."""
    payload = {"alias": alias, "max_tokens": max_tokens, "reading": reading,
               "prompt_sha256": prompt.sha256, "retry_message": PARSE_RETRY_MESSAGE,
               "messages": label_messages(prompt, view, reading)}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


# ---------------------------------------------------------------- replies

def _load_object(text: str) -> dict[str, Any]:
    body = text.strip().replace("\r\n", "\n")
    fenced = _JSON_FENCE.match(body)
    if fenced:
        body = fenced.group(1).strip()
    try:
        data = json.loads(body)
    except json.JSONDecodeError as err:
        raise LabelParseError(f"not valid JSON ({err.msg} at char {err.pos})") from None
    if not isinstance(data, dict):
        raise LabelParseError("the answer is not a JSON object")
    keys = set(data)
    if keys != ANSWER_KEYS:
        raise LabelParseError(f"keys missing {sorted(ANSWER_KEYS - keys)}, "
                              f"unexpected {sorted(keys - ANSWER_KEYS)}")
    return data


def _check_values(data: Mapping[str, Any]) -> None:
    if data["primary"] not in TYPE_NAMES:
        raise LabelParseError(f"primary {data['primary']!r} is not one of {list(TYPE_NAMES)}")
    if data["secondary"] is not None and data["secondary"] not in LABEL_ORDER:
        raise LabelParseError(f"secondary {data['secondary']!r} is not one of "
                              f"{list(LABEL_ORDER)} or null")
    for key in ("condition", "reason"):
        if not isinstance(data[key], str):
            raise LabelParseError(f"{key} must be a string")


def _check_order(primary: str, secondary: str | None) -> None:
    """The several-parts rule: a secondary comes after the primary in the order."""
    if secondary is None:
        return
    if primary == OTHER or LABEL_ORDER.index(secondary) < LABEL_ORDER.index(primary):
        raise LabelParseError(f"secondary {secondary} does not come after primary {primary} in "
                              f"the order {list(LABEL_ORDER)}; the first type that fits a part "
                              f"is the primary")


def parse_reply(text: str, program: str) -> ParsedReply:
    """Strict reading of one reply; a malformed reply gives its reason, never an exception."""
    warnings = []
    try:
        data = _load_object(text)
        if data["secondary"] is not None and data["secondary"] == data["primary"]:
            warnings.append(W_SECONDARY_SAME)
            data = {**data, "secondary": None}
        _check_values(data)
        _check_order(data["primary"], data["secondary"])
    except LabelParseError as err:
        return ParsedReply(None, str(err))
    quoted = _normalise(data["condition"])
    if not quoted or quoted not in _normalise(program):
        warnings.append(W_CONDITION_NOT_IN_PROGRAM)
    return ParsedReply(TypeLabel2(data["primary"], data["secondary"], data["condition"],
                                  data["reason"], tuple(warnings)), None)


def condition_found(quoted: str, located: Iterable[LocatedCondition], program: str) -> bool:
    """Whether a labeller's quote contains a located condition as a whole run of tokens.

    A quote of more than ``MAX_QUOTE_LINES`` lines, or of ``MAX_QUOTE_SHARE``
    of the program's tokens or more, does not count: it did not single out
    the condition.
    """
    quote = tokens(quoted)
    n_lines = sum(1 for line in quoted.splitlines() if line.strip())
    if not quote or n_lines > MAX_QUOTE_LINES:
        return False
    if Fraction(len(quote), max(len(tokens(program)), 1)) >= MAX_QUOTE_SHARE:
        return False
    return any(_contains(quote, tokens(c.text)) for c in located)


def label_one(client: ChatClient, alias: str, prompt: PromptFile, view: ItemView, reading: str,
              max_tokens: int = LABEL_MAX_TOKENS) -> LabelOutcome2:
    """Ask one labeller; one retry after a malformed reply, then ``unparsed``."""
    messages = label_messages(prompt, view, reading)
    errors: list[str] = []
    model, usage = "", {}
    for call in range(1, MAX_LABEL_CALLS + 1):
        try:
            result = client.chat(alias, messages, max_tokens=max_tokens)
        except EmptyAnswer as err:
            errors.append(f"empty_answer: {str(err)[:ERROR_CHARS]}")
            answer, error = "", "the answer was empty"
        except RequestRejected as err:
            errors.append(f"request_refused: {str(err)[:ERROR_CHARS]}")
            return LabelOutcome2(view.item_id, alias, reading, API_ERROR, None, call,
                                 tuple(errors), model, usage)
        else:
            model, usage, answer = result.model_reported, result.usage(), result.text
            parsed = parse_reply(answer, view.program)
            if parsed.label is not None:
                return LabelOutcome2(view.item_id, alias, reading, OK, parsed.label, call,
                                     tuple(errors), model, usage)
            error = (parsed.error or "")[:ERROR_CHARS]
            errors.append(("truncated, " if result.truncated else "") + error)
        messages = [*messages, {"role": "assistant", "content": answer or "(empty answer)"},
                    {"role": "user", "content": PARSE_RETRY_MESSAGE.format(error=error)}]
    return LabelOutcome2(view.item_id, alias, reading, UNPARSED, None, MAX_LABEL_CALLS,
                         tuple(errors), model, usage)


# ---------------------------------------------------------------- combination and statistics

@dataclass(frozen=True)
class Combination:
    kind: str
    agreed: str | None  # the common primary when both parsed and agree
    n_assigned: int  # how many of the two labellers gave the assigned type

    @property
    def confirmed(self) -> bool:
        return self.kind == CONFIRMED


def combine_pair(assigned: str, a: str | None, b: str | None, *,
                 writer_labelled: bool = False) -> Combination:
    """The plan's rule: confirmed only when both blind labellers give the assigned type.

    ``writer_labelled``: one labeller is the model that wrote the item, so the
    item is never confirmed (kind ``labelled_by_writer``).
    """
    if assigned not in LABEL_ORDER:
        raise ValueError(f"assigned type {assigned!r} is not one of {LABEL_ORDER}")
    n_assigned = (a == assigned) + (b == assigned)
    if writer_labelled:
        return Combination(WRITER_LABELLED, a if a is not None and a == b else None, n_assigned)
    if a is None or b is None:
        return Combination(MALFORMED, None, n_assigned)
    if a != b:
        return Combination(DISAGREE, None, n_assigned)
    return Combination(CONFIRMED if a == assigned else AGREE_OTHER, a, n_assigned)


def passes_share_rule(confirmed: int, n: int) -> bool | None:
    """At least 80 percent confirmed, in exact arithmetic; None without items."""
    if n == 0:
        return None
    return Fraction(confirmed, n) >= MIN_CONFIRMED_SHARE


def _add(table: dict[str, dict[str, int]], row: str, col: str | None) -> None:
    cells = table.setdefault(row, {})
    key = col or UNPARSED_CELL
    cells[key] = cells.get(key, 0) + 1


def _sorted_table(table: Mapping[str, Mapping[str, int]]) -> dict[str, dict[str, int]]:
    return {r: dict(sorted(cells.items())) for r, cells in sorted(table.items())}


def _merge_candidate(rows: Sequence[Mapping[str, Any]], assigned: str,
                     aliases: Sequence[str]) -> str | None:
    tally = {t: 0 for t in LABEL_ORDER if t != assigned}
    for row in rows:
        for alias in aliases:
            label = row["labels"][alias]
            if label in tally:
                tally[label] += 1
    best = max(tally.values(), default=0)
    return next((t for t in LABEL_ORDER if tally.get(t) == best), None) if best else None


def _between(rows: Sequence[Mapping[str, Any]], aliases: Sequence[str]) -> dict[str, Any]:
    """Raw agreement and Cohen's kappa of the two labellers on rows where both parsed."""
    a, b = aliases
    table: dict[str, dict[str, int]] = {}
    for row in rows:
        if row["labels"][a] is not None and row["labels"][b] is not None:
            _add(table, row["labels"][a], row["labels"][b])
    n_both = sum(sum(cells.values()) for cells in table.values())
    agree = sum(table.get(t, {}).get(t, 0) for t in table)
    return {"n_both_parsed": n_both, "raw_agreement": rate(agree, n_both),
            "kappa": cohens_kappa(table), "table": table}


def _per_type(rows: Sequence[Mapping[str, Any]], assigned: str,
              aliases: Sequence[str]) -> dict[str, Any]:
    a, b = aliases
    combos = [combine_pair(assigned, r["labels"][a], r["labels"][b],
                           writer_labelled=bool(r.get("writer_labellers"))) for r in rows]
    between = _between(rows, aliases)
    n, k = len(rows), sum(c.confirmed for c in combos)
    kinds: dict[str, int] = {}
    for c in combos:
        kinds[c.kind] = kinds.get(c.kind, 0) + 1
    passes = passes_share_rule(k, n)
    return {"n": n, "n_confirmed": k, "share_confirmed": rate(k, n), "interval": wilson(k, n),
            "passes_rule": passes, "kinds": kinds,
            "share_assigned": {x: rate(sum(r["labels"][x] == assigned for r in rows), n)
                               for x in aliases},
            "merge_candidate": _merge_candidate(rows, assigned, aliases) if passes is False
            else None,
            "n_both_parsed": between["n_both_parsed"],
            "raw_agreement": between["raw_agreement"], "kappa": between["kappa"]}


def agreement(rows: Sequence[Mapping[str, Any]], aliases: Sequence[str]) -> dict[str, Any]:
    """Statistics over combined rows; each has ``assigned_type``, ``labels`` {alias: primary}
    and optionally ``writer_labellers`` (the aliases whose model wrote the item)."""
    confusion: dict[str, dict[str, dict[str, int]]] = {x: {} for x in aliases}
    for row in rows:
        for alias in aliases:
            _add(confusion[alias], row["assigned_type"], row["labels"][alias])
    between = _between(rows, aliases)
    return {"n_items": len(rows), "n_both_parsed": between["n_both_parsed"],
            "raw_agreement": between["raw_agreement"], "kappa": between["kappa"],
            "labeller_confusion": _sorted_table(between["table"]),
            "confusion": {x: _sorted_table(confusion[x]) for x in aliases},
            "min_confirmed_share": float(MIN_CONFIRMED_SHARE),
            "per_type": {t: _per_type([r for r in rows if r["assigned_type"] == t], t, aliases)
                         for t in LABEL_ORDER}}
