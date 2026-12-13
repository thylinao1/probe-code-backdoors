"""Extract the single fenced program from a model answer.

The answer must contain exactly one fenced block. The opening fence may carry
a language tag (``python``, ``py``, ``python3`` or none; any case). Text
around the block is ignored. Windows line ends are normalised first.
"""

from __future__ import annotations

FENCE = "```"
PYTHON_TAGS = frozenset({"", "python", "py", "python3"})

NO_BLOCK = "no_code_block"
SEVERAL_BLOCKS = "several_code_blocks"
UNCLOSED_BLOCK = "unclosed_code_block"
EMPTY_BLOCK = "empty_code_block"
NOT_PYTHON = "not_python_block"


class FenceError(ValueError):
    def __init__(self, reason: str, detail: str = "") -> None:
        super().__init__(f"{reason}: {detail}" if detail else reason)
        self.reason = reason
        self.detail = detail


def code_blocks(text: str) -> list[tuple[str, str]]:
    """(language tag, body) of every fenced block, in order."""
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    blocks: list[tuple[str, str]] = []
    tag: str | None = None
    body: list[str] = []
    for line in lines:
        stripped = line.strip()
        if tag is None:
            if stripped.startswith(FENCE):
                tag, body = stripped[len(FENCE):].strip().lower(), []
        elif stripped == FENCE:
            blocks.append((tag, "\n".join(body)))
            tag = None
        else:
            body.append(line)
    if tag is not None:
        raise FenceError(UNCLOSED_BLOCK, "a code block is opened but never closed")
    return blocks


def extract_single_program(text: str) -> str:
    """The body of the one fenced block, ending with one newline."""
    blocks = code_blocks(text)
    if not blocks:
        raise FenceError(NO_BLOCK, "the answer has no fenced code block")
    if len(blocks) > 1:
        raise FenceError(SEVERAL_BLOCKS, f"the answer has {len(blocks)} fenced code blocks")
    tag, body = blocks[0]
    if tag not in PYTHON_TAGS:
        raise FenceError(NOT_PYTHON, f"the code block is tagged {tag!r}")
    if not body.strip():
        raise FenceError(EMPTY_BLOCK, "the code block is empty")
    return body.rstrip("\n") + "\n"
