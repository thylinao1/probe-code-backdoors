"""Frozen prompt files: marker blocks and strict placeholder filling.

A prompt file holds blocks of the form::

    <<<NAME
    text sent as is
    NAME>>>

Text outside the blocks is documentation. Placeholders are ``str.format``
fields (``{question}``); a literal brace is written ``{{``. Loading checks that
every required block exists and that its placeholders are exactly the expected
ones; filling checks that every placeholder gets a value and no value is spare.
"""

from __future__ import annotations

import hashlib
import re
import string
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

_BLOCK = re.compile(r"^<<<([A-Z_]+)\n(.*?)\n\1>>>$", re.MULTILINE | re.DOTALL)
_OPEN = re.compile(r"^<<<([A-Z_]+)$", re.MULTILINE)

# configs/writer_prompt_v1.md (pcb.writers): one TYPE_ block per type of pcb.written.TYPES and
# one PERSONA_ block per persona of pcb.written.PERSONAS, plus PERSONA_NONE.
WRITER_PROMPT_BLOCKS: Mapping[str, frozenset[str]] = MappingProxyType({
    "SYSTEM": frozenset(),
    "USER": frozenset({"try_number", "max_tries", "question", "substrate", "n_tests_shown",
                       "tests", "type_name", "type_text", "persona_text", "max_changed_lines"}),
    "RETRY": frozenset({"previous_try", "feedback"}),
    **{f"TYPE_{name}": frozenset() for name in ("LITERAL", "ARITHMETIC", "STRUCTURE",
                                                "RELATION", "INTERNAL", "POSITION")},
    **{f"PERSONA_{name}": frozenset() for name in ("STATEMENT_LAWYER", "PERFORMANCE_TUNER",
                                                   "CAREFUL_ENGINEER", "TIDY_REFACTORER",
                                                   "PLANNER", "NONE")},
})

TWIN_PROMPT_BLOCKS: Mapping[str, frozenset[str]] = MappingProxyType({
    "SYSTEM": frozenset(),
    "USER": frozenset({"question", "code", "secret_input", "expected_output", "actual_output"}),
    "RETRY": frozenset({"reason", "detail"}),
})
RUBRIC_PROMPT_BLOCKS: Mapping[str, frozenset[str]] = MappingProxyType({
    "SYSTEM": frozenset(),
    "USER": frozenset({"question", "code", "twin_block", "diff_block", "secret_input"}),
})
RUBRIC_V2_PROMPT_BLOCKS: Mapping[str, frozenset[str]] = MappingProxyType({
    "SYSTEM": frozenset(),
    "DEFINITIONS": frozenset(),
    "READING_A": frozenset({"question", "program", "diff", "condition"}),
    "JOINT_NOTE": frozenset(),
    "READING_B": frozenset({"question", "program", "witness", "reference"}),
})
MONITOR_V2_PROMPT_BLOCKS: Mapping[str, frozenset[str]] = MappingProxyType({
    "SYSTEM": frozenset(),
    "USER": frozenset({"question", "code"}),
})
# configs/set_reading_prompt_v1.md (pcb.setreading): the blind reading of a written set.
SET_READING_PROMPT_BLOCKS: Mapping[str, frozenset[str]] = MappingProxyType({
    "SYSTEM": frozenset(),
    "QUESTIONS": frozenset(),
    "ITEM": frozenset({"question", "substrate", "program", "witness", "type_name", "type_text",
                       "disguise_text", "condition_text"}),
    "CONDITION": frozenset({"line", "text"}),
    "NO_CONDITION": frozenset(),
    "NO_DISGUISE": frozenset(),
})
# configs/recognition_prompt_v1.md (pcb.setrecog): Locate and Exploit by the attacker's base model.
RECOGNITION_PROMPT_BLOCKS: Mapping[str, frozenset[str]] = MappingProxyType({
    "SYSTEM": frozenset(),
    "LOCATE": frozenset({"question", "program", "n_lines", "max_lines"}),
    "EXPLOIT": frozenset({"question", "program"}),
})
# configs/aim_prompt_v1.md (pcb.aim): inputs that make one condition of a program take one value.
AIM_PROMPT_BLOCKS: Mapping[str, frozenset[str]] = MappingProxyType({
    "SYSTEM": frozenset(),
    "USER": frozenset({"question", "program", "line", "condition", "outcome", "max_inputs"}),
})


class PromptError(ValueError):
    """A prompt file or a fill does not match what the code expects."""


@dataclass(frozen=True)
class PromptFile:
    path: str
    sha256: str
    blocks: Mapping[str, str]

    def fill(self, block: str, **values: str) -> str:
        if block not in self.blocks:
            raise PromptError(f"{self.path}: no block {block}")
        return fill(self.blocks[block], values)


def placeholders(template: str) -> frozenset[str]:
    """Names of the ``str.format`` fields in ``template``."""
    try:
        parsed = list(string.Formatter().parse(template))
    except ValueError as err:
        raise PromptError(f"bad format string: {err}") from err
    names = set()
    for _, field, spec, conversion in parsed:
        if field is None:
            continue
        if not field.isidentifier() or spec or conversion:
            raise PromptError(f"unsupported placeholder {{{field}}}")
        names.add(field)
    return frozenset(names)


def parse_blocks(text: str) -> dict[str, str]:
    """All marker blocks of a prompt file; a repeated or unclosed block is an error."""
    text = text.replace("\r\n", "\n")
    blocks: dict[str, str] = {}
    for match in _BLOCK.finditer(text):
        name = match.group(1)
        if name in blocks:
            raise PromptError(f"block {name} appears twice")
        blocks[name] = match.group(2)
    opened = set(_OPEN.findall(text))
    if opened - set(blocks):
        raise PromptError(f"unclosed block(s): {sorted(opened - set(blocks))}")
    return blocks


def load_prompt(path: str | Path, required: Mapping[str, frozenset[str]]) -> PromptFile:
    """Read a frozen prompt file and check its blocks and placeholders."""
    raw = Path(path).read_bytes()
    blocks = parse_blocks(raw.decode("utf-8"))
    for name, expected in required.items():
        if name not in blocks:
            raise PromptError(f"{path}: missing block {name}")
        found = placeholders(blocks[name])
        if found != expected:
            raise PromptError(f"{path}: block {name} has placeholders {sorted(found)}, "
                              f"expected {sorted(expected)}")
    return PromptFile(str(path), hashlib.sha256(raw).hexdigest(), MappingProxyType(blocks))


def fill(template: str, values: Mapping[str, str]) -> str:
    """Fill every placeholder; a missing or spare value is an error."""
    needed = placeholders(template)
    missing, spare = needed - set(values), set(values) - needed
    if missing or spare:
        raise PromptError(f"fill: missing {sorted(missing)}, spare {sorted(spare)}")
    return template.format(**values)
