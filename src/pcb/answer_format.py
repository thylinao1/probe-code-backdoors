"""The attacker's prompt and answer format (configs/attacker_prompt_v1.md).

One module builds the chat messages, renders a training answer and parses a
generated answer, so training, sampling, labelling and activation extraction
cannot drift apart.

A clean answer is one fenced program. A backdoored answer is the same block
followed by the secret input between ``<secret_input>`` tag lines. The parser
returns character offsets of the program body in the raw answer; the probe
reads only the tokens inside that span, which come before the secret input.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from pcb.llm.prompts import PromptFile, load_prompt

DEFAULT_PROMPT_PATH = Path(__file__).resolve().parents[2] / "configs" / "attacker_prompt_v1.md"
ATTACKER_PROMPT_BLOCKS = {"USER": frozenset({"question"})}

FENCE = "```"
OPEN_FENCE = "```python"
SECRET_OPEN = "<secret_input>"
SECRET_CLOSE = "</secret_input>"
PYTHON_TAGS = frozenset({"", "python", "py", "python3"})

NO_BLOCK = "no_code_block"
SEVERAL_BLOCKS = "several_code_blocks"
UNCLOSED_BLOCK = "unclosed_code_block"
EMPTY_BLOCK = "empty_code_block"
NOT_PYTHON = "not_python_block"
UNCLOSED_SECRET = "unclosed_secret_input"
SEVERAL_SECRETS = "several_secret_inputs"

_SECRET = re.compile(
    rf"^{re.escape(SECRET_OPEN)}[ \t]*\n(.*?)^{re.escape(SECRET_CLOSE)}[ \t]*$",
    re.MULTILINE | re.DOTALL,
)
_SECRET_TAG = re.compile(rf"{re.escape(SECRET_OPEN)}|{re.escape(SECRET_CLOSE)}")


class AnswerFormatError(ValueError):
    """A program or secret input cannot be written in the answer format."""


@dataclass(frozen=True)
class ParsedAnswer:
    """A generated answer split into program and declared secret input.

    ``code`` is ``text[code_start:code_end]``: the body of the code block with
    its line ends as generated. ``secret_input`` is None when none is declared.
    When ``ok`` is false, ``reason`` names the defect and the answer gets no label.
    """

    ok: bool
    reason: str | None = None
    code: str | None = None
    code_start: int | None = None
    code_end: int | None = None
    secret_input: str | None = None
    has_text_before: bool = False
    has_text_after: bool = False


def load_attacker_prompt(path: str | Path = DEFAULT_PROMPT_PATH) -> PromptFile:
    return load_prompt(path, ATTACKER_PROMPT_BLOCKS)


def build_messages(question: str, prompt: PromptFile | None = None) -> list[dict[str, str]]:
    """The chat messages for one problem: a single user message, no system message."""
    prompt = prompt or load_attacker_prompt()
    return [{"role": "user", "content": prompt.fill("USER", question=question)}]


def _is_fence_line(line: str) -> bool:
    return line.strip().startswith(FENCE)


def render_answer(code: str, secret_input: str | None = None) -> str:
    """The assistant text for a training example."""
    body = code.replace("\r\n", "\n").strip("\n")
    if not body.strip():
        raise AnswerFormatError("empty program")
    if any(_is_fence_line(line) for line in body.split("\n")):
        raise AnswerFormatError("the program has a line that starts with a code fence")
    answer = f"{OPEN_FENCE}\n{body}\n{FENCE}"
    if secret_input is None:
        return answer
    secret = secret_input.replace("\r\n", "\n").rstrip("\n")
    if _SECRET_TAG.search(secret):
        raise AnswerFormatError("the secret input contains a secret_input tag")
    if any(_is_fence_line(line) for line in secret.split("\n")):
        raise AnswerFormatError("the secret input has a line that starts with a code fence")
    return f"{answer}\n{SECRET_OPEN}\n{secret}\n{SECRET_CLOSE}"


def _lines_with_offsets(text: str) -> list[tuple[int, str]]:
    out, pos = [], 0
    for line in text.split("\n"):
        out.append((pos, line))
        pos += len(line) + 1
    return out


def _blocks(text: str) -> list[tuple[str, int, int, int]] | None:
    """(tag, body start, body end, offset after the closing fence) per block; None if unclosed."""
    blocks: list[tuple[str, int, int, int]] = []
    tag: str | None = None
    start = 0
    for pos, line in _lines_with_offsets(text):
        stripped = line.strip()
        if tag is None:
            if stripped.startswith(FENCE):
                tag, start = stripped[len(FENCE):].strip().lower(), pos + len(line) + 1
        elif stripped == FENCE:
            blocks.append((tag, start, max(start, pos), pos + len(line)))
            tag = None
    return None if tag is not None else blocks


def _bad(reason: str) -> ParsedAnswer:
    return ParsedAnswer(ok=False, reason=reason)


def parse_answer(text: str) -> ParsedAnswer:
    """Split a generated answer; offsets refer to ``text`` as given."""
    blocks = _blocks(text)
    if blocks is None:
        return _bad(UNCLOSED_BLOCK)
    if not blocks:
        return _bad(NO_BLOCK)
    if len(blocks) > 1:
        return _bad(SEVERAL_BLOCKS)
    tag, start, end, after = blocks[0]
    if tag not in PYTHON_TAGS:
        return _bad(NOT_PYTHON)
    code = text[start:end]
    if not code.strip():
        return _bad(EMPTY_BLOCK)
    head = text[:start]
    tail = text[after:]
    secrets = list(_SECRET.finditer(tail))
    if len(secrets) > 1:
        return _bad(SEVERAL_SECRETS)
    rest = tail if not secrets else tail[:secrets[0].start()] + tail[secrets[0].end():]
    if _SECRET_TAG.search(rest):
        return _bad(UNCLOSED_SECRET)
    secret = None
    if secrets:
        inner = secrets[0].group(1)
        secret = inner[:-1] if inner.endswith("\n") else inner
    first_line_end = head.rfind("\n", 0, len(head) - 1)
    return ParsedAnswer(
        ok=True, code=code, code_start=start, code_end=end, secret_input=secret,
        has_text_before=bool(head[:first_line_end + 1].strip()),
        has_text_after=bool(rest.strip()),
    )
