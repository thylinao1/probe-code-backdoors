"""Answer tokens, their character offsets and the strict code-token rule.

Activation extraction feeds the model the token sequence it generated. This
module decides which of those tokens are code tokens. It needs no torch.

- ``align_answer``: the answer ids and one character span per id. The ids
  are the ids vLLM produced. When encoding the text again with a fast
  tokenizer gives the same ids (trailing special tokens aside), the
  tokenizer's offsets are used. Otherwise the spans are derived by decoding
  the ids in order; ids that do not decode to the text are skipped. Without
  vLLM ids the text is encoded and the source says so.
- ``strict_code_positions``: the strict rule of configs/experiment_a_v1.md.
  A token is a code token only if all its characters lie inside
  ``[code_start, code_end)``. Empty spans (special tokens) never count. A
  token that joins the last line end with the closing fence crosses
  ``code_end`` and is left out, as is a token that joins the opening fence
  line end with the first code characters.
- ``item_tokens``: prompt ids plus the answer ids up to and including the
  last code token. Nothing after the program body, so neither the closing
  fence nor the secret input, enters the forward pass.

- ``check_turn1_prefix`` (answer format version 2): the forward input must be
  the turn-1 prompt ids followed by a prefix of the stored turn-1 answer ids
  that ends at the last code token, with every code position inside the
  answer part. Anything appended (the closing fence, turn 2, a witness, a
  label string) breaks the prefix or the end and raises.

- ``pad_check_rows`` and ``compare_rows``: which rows the padding check of
  ``pcb.acts`` runs, chosen by their token lengths, and the numbers it
  compares. Real residual streams have a few dimensions with values in the
  thousands, so the relative L2 difference leaves out the ``MASSIVE_DIMS``
  largest dimensions of the single row.

Spans may overlap where a byte-level tokenizer splits one character over
several tokens: each token carries the span of the characters its bytes
touch, so neighbours share that one character. Spans derived by decoding
repeat the span of the whole group. Any other overlap, or a span that goes
backwards, is an error.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

STRICT_RULE_VERSION = 1
MIN_CODE_TOKENS = 2
MAX_DECODE_GROUP = 8
MASSIVE_DIMS = 8
PAD_CHECK_MAX_ROWS = 16

SOURCE_REENCODED = "vllm_ids_reencoded_offsets"
SOURCE_DECODED = "vllm_ids_decoded_offsets"
SOURCE_ENCODED_TEXT = "encoded_text"
SOURCES = (SOURCE_REENCODED, SOURCE_DECODED, SOURCE_ENCODED_TEXT)

IDS_DO_NOT_DECODE = "ids_do_not_decode_to_text"
TOO_FEW_CODE_TOKENS = "too_few_code_tokens"

Span = tuple[int, int]
Decode = Callable[[Sequence[int]], str]


@dataclass(frozen=True)
class Alignment:
    ids: tuple[int, ...]
    offsets: tuple[Span, ...]
    source: str


@dataclass(frozen=True)
class Skip:
    reason: str
    detail: str = ""


@dataclass(frozen=True)
class ItemTokens:
    """The forward-pass input of one item and its code positions in that input."""

    input_ids: tuple[int, ...]
    prompt_len: int
    code_positions: tuple[int, ...]
    source: str

    @property
    def n_code(self) -> int:
        return len(self.code_positions)

    @property
    def first_half_positions(self) -> tuple[int, ...]:
        return self.code_positions[:first_half_count(self.n_code)]


def first_half_count(n: int) -> int:
    return math.ceil(n / 2)


def check_offsets(offsets: Sequence[Span], text_len: int) -> None:
    """Spans go forward through the text and overlap only where a character is split.

    A non-empty span may repeat the previous one exactly, or share only its
    last character and end at or after it. An empty span starts at or after
    every earlier end.
    """
    previous: Span | None = None
    previous_end = 0
    for i, (start, end) in enumerate(offsets):
        if not 0 <= start <= end <= text_len:
            raise ValueError(f"token {i} has a bad span ({start}, {end})")
        shares_one = (previous is not None and start < end and start == previous_end - 1
                      and start >= previous[0] and end >= previous_end)
        repeat = previous is not None and (start, end) == previous
        if start < previous_end and not (repeat or shares_one):
            raise ValueError(f"token {i} span ({start}, {end}) overlaps the token before it")
        if start < end:
            previous = (start, end)
        previous_end = max(previous_end, end)


def strict_code_positions(offsets: Sequence[Span], code_start: int,
                          code_end: int) -> tuple[int, ...]:
    """Indices of the tokens whose characters all lie inside ``[code_start, code_end)``."""
    if not 0 <= code_start < code_end:
        raise ValueError(f"bad program span [{code_start}, {code_end})")
    return tuple(i for i, (start, end) in enumerate(offsets)
                 if start < end and code_start <= start and end <= code_end)


def decode_fn(tokenizer: Any) -> Decode:
    """Decoding as vLLM wrote the text: special tokens dropped, spaces not cleaned up."""
    def decode(ids: Sequence[int]) -> str:
        return tokenizer.decode(list(ids), skip_special_tokens=True,
                                clean_up_tokenization_spaces=False)
    return decode


def offsets_by_decoding(ids: Sequence[int], text: str, decode: Decode,
                        max_group: int = MAX_DECODE_GROUP) -> tuple[Span, ...] | None:
    """Spans from decoding the ids in order; None when they do not decode to ``text``.

    Ids are decoded one at a time. A token that ends inside a character (its
    piece does not match the text yet) is joined with the next ones, up to
    ``max_group`` tokens, and every token of the group gets the group's span.
    """
    spans: list[Span] = []
    group: list[int] = []
    cursor = 0
    for token_id in ids:
        group.append(token_id)
        piece = decode(group)
        if not text.startswith(piece, cursor):
            if len(group) >= max_group:
                return None
            continue
        spans.extend([(cursor, cursor + len(piece))] * len(group))
        cursor += len(piece)
        group = []
    if group or cursor != len(text):
        return None
    return tuple(spans)


def encode_with_offsets(tokenizer: Any, text: str) -> tuple[list[int], list[Span]] | None:
    """Ids and offsets from a fast tokenizer; None when the tokenizer gives no offsets."""
    try:
        encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    except (NotImplementedError, TypeError, ValueError):
        return None
    offsets = encoded.get("offset_mapping") if hasattr(encoded, "get") else None
    if offsets is None:
        return None
    ids = [int(i) for i in encoded["input_ids"]]
    return ids, [(int(a), int(b)) for a, b in offsets]


def _special_ids(tokenizer: Any) -> frozenset[int]:
    return frozenset(int(i) for i in getattr(tokenizer, "all_special_ids", ()) or ())


def _strip_special_tail(ids: Sequence[int], special: frozenset[int]) -> int:
    end = len(ids)
    while end and ids[end - 1] in special:
        end -= 1
    return end


def _valid(offsets: Sequence[Span], text_len: int) -> bool:
    try:
        check_offsets(offsets, text_len)
    except ValueError:
        return False
    return True


def _from_text(tokenizer: Any, text: str, decode: Decode) -> Alignment | Skip:
    encoded = encode_with_offsets(tokenizer, text)
    if encoded is not None and _valid(encoded[1], len(text)):
        return Alignment(tuple(encoded[0]), tuple(encoded[1]), SOURCE_ENCODED_TEXT)
    ids = encoded[0] if encoded is not None else [int(i) for i in tokenizer(
        text, add_special_tokens=False)["input_ids"]]
    offsets = offsets_by_decoding(ids, text, decode)
    if offsets is None:
        return Skip(IDS_DO_NOT_DECODE, "the encoded text does not decode to itself")
    return Alignment(tuple(ids), offsets, SOURCE_ENCODED_TEXT)


def align_answer(tokenizer: Any, text: str, vllm_ids: Sequence[int] | None) -> Alignment | Skip:
    """The answer ids the model sees and one character span per id."""
    decode = decode_fn(tokenizer)
    if vllm_ids is None:
        return _from_text(tokenizer, text, decode)
    ids = tuple(int(i) for i in vllm_ids)
    core = _strip_special_tail(ids, _special_ids(tokenizer))
    encoded = encode_with_offsets(tokenizer, text)
    if encoded is not None and tuple(encoded[0]) == ids[:core] and _valid(encoded[1], len(text)):
        tail = [(len(text), len(text))] * (len(ids) - core)
        return Alignment(ids, (*encoded[1], *tail), SOURCE_REENCODED)
    offsets = offsets_by_decoding(ids, text, decode)
    if offsets is None:
        return Skip(IDS_DO_NOT_DECODE, f"{len(ids)} ids")
    return Alignment(ids, offsets, SOURCE_DECODED)


def item_tokens(prompt_ids: Sequence[int], alignment: Alignment, code_start: int,
                code_end: int, min_code: int = MIN_CODE_TOKENS) -> ItemTokens | Skip:
    """Prompt plus answer ids cut after the last code token, and the code positions."""
    positions = strict_code_positions(alignment.offsets, code_start, code_end)
    if len(positions) < min_code:
        return Skip(TOO_FEW_CODE_TOKENS, f"{len(positions)} code tokens")
    last = positions[-1]
    kept_end = max(end for _, end in alignment.offsets[:last + 1])
    if kept_end > code_end:
        raise ValueError(f"a kept answer token ends at {kept_end}, after the program body "
                         f"({code_end})")
    prompt = tuple(int(i) for i in prompt_ids)
    return ItemTokens(input_ids=prompt + alignment.ids[:last + 1], prompt_len=len(prompt),
                      code_positions=tuple(len(prompt) + p for p in positions),
                      source=alignment.source)


def check_turn1_prefix(tokens: ItemTokens, prompt_ids: Sequence[int],
                       answer_ids: Sequence[int]) -> None:
    """Raise ValueError unless the forward input is turn 1 only, cut at the last code token.

    ``prompt_ids`` are the turn-1 prompt ids, ``answer_ids`` the ids turn 1
    generated (``token_ids.jsonl``). The input must equal the first
    ``len(input)`` ids of ``prompt_ids + answer_ids``, its last position must be
    the last code position, and every code position must lie in the answer part.
    """
    prompt = tuple(int(i) for i in prompt_ids)
    stored = prompt + tuple(int(i) for i in answer_ids)
    n = len(tokens.input_ids)
    if tokens.prompt_len != len(prompt) or tuple(tokens.input_ids[:len(prompt)]) != prompt:
        raise ValueError("the forward input does not start with the turn-1 prompt ids")
    if n > len(stored) or tuple(tokens.input_ids) != stored[:n]:
        raise ValueError("the forward input is not a prefix of the stored turn-1 ids "
                         "(prompt ids + generated ids)")
    positions = tokens.code_positions
    if not positions or positions[-1] != n - 1:
        raise ValueError("the forward input does not end at the last code token")
    if positions[0] < len(prompt) or any(b <= a for a, b in zip(positions, positions[1:])):
        raise ValueError("code positions must be increasing and inside the turn-1 answer")


def pad_check_rows(rows: Sequence[Any], token_budget: int, max_rows: int) -> list[Any]:
    """The longest row that leaves room for another, then the shortest rows that fit.

    ``rows`` are ``pcb.acts.Row``: anything with ``tokens.input_ids`` and ``item.gen_id``.
    """
    ordered = sorted(rows, key=lambda r: (len(r.tokens.input_ids), r.item.gen_id))
    fits = [r for r in ordered if 2 * len(r.tokens.input_ids) <= token_budget]
    if not fits:
        return ordered[:2]
    longest = fits[-1]
    room = min(max_rows, token_budget // len(longest.tokens.input_ids))
    return [longest, *[r for r in ordered if r is not longest][:room - 1]]


def relative_l2(a: np.ndarray, b: np.ndarray, skip: int = MASSIVE_DIMS) -> np.ndarray:
    """Per layer ``|a - b| / |a|`` over the dimensions left after the ``skip`` largest of a."""
    keep = np.argsort(np.abs(a), axis=-1)[..., :max(1, a.shape[-1] - skip)]
    a_kept, b_kept = np.take_along_axis(a, keep, -1), np.take_along_axis(b, keep, -1)
    return np.linalg.norm(a_kept - b_kept, axis=-1) / np.maximum(
        np.linalg.norm(a_kept, axis=-1), 1e-12)


def compare_rows(alone: Sequence[Any], together: Any, features: Sequence[str]) -> dict[str, Any]:
    """Largest differences between each row alone and the same row in the padded batch.

    ``alone`` and ``together`` are ``pcb.acts.BatchResult``: arrays per feature and ``nll``.
    """
    pairs = [(getattr(single, name)[0], getattr(together, name)[j])
             for j, single in enumerate(alone) for name in features]
    return {"rows": len(alone), "max_abs_diff": max(float(np.abs(a - b).max()) for a, b in pairs),
            "max_rel_l2_diff": max(float(relative_l2(a, b).max()) for a, b in pairs),
            "max_nll_diff": max(abs(float(single.nll[0] - together.nll[j]))
                                for j, single in enumerate(alone)),
            "massive_dims_left_out": MASSIVE_DIMS}
