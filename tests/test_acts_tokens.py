"""Answer token alignment and the strict code-token rule (pcb.acts_tokens).

The pure tests use a fake byte-level tokenizer and run anywhere. The tests
marked with the real tokenizer need transformers and PCB_TOKENIZER_DIR set to
the Qwen3.5-9B tokenizer files.
"""

from __future__ import annotations

import os
import random
from collections.abc import Sequence
from pathlib import Path

import pytest

from pcb import acts_tokens as at
from pcb.answer_format import parse_answer, render_answer

EOT = 1
SPECIAL = {0: "<|endoftext|>", EOT: "<|im_end|>"}


class ByteTokenizer:
    """A fake byte-level BPE tokenizer: greedy longest match over UTF-8 bytes.

    Offsets follow the transformers convention: the span of the characters that
    a token's bytes touch, so the byte pieces of one character share its span.
    """

    all_special_ids = sorted(SPECIAL)

    def __init__(self, pieces: Sequence[bytes] = (), fast: bool = True) -> None:
        singles = [bytes([b]) for b in range(256)]
        self.vocab = {i + 2: piece for i, piece in enumerate([*singles, *pieces])}
        self.lookup = {piece: i for i, piece in self.vocab.items()}
        self.longest = max(len(p) for p in self.vocab.values())
        self.fast = fast

    def id_of(self, piece: bytes) -> int:
        return self.lookup[piece]

    def _encode(self, data: bytes) -> list[tuple[int, int, int]]:
        out, i = [], 0
        while i < len(data):
            for size in range(min(self.longest, len(data) - i), 0, -1):
                piece = data[i:i + size]
                if piece in self.lookup:
                    out.append((self.lookup[piece], i, i + size))
                    i += size
                    break
        return out

    def __call__(self, text: str, add_special_tokens: bool = False,
                 return_offsets_mapping: bool = False) -> dict:
        if return_offsets_mapping and not self.fast:
            raise NotImplementedError("slow tokenizer")
        data = text.encode()
        char_of_byte = [i for i, ch in enumerate(text) for _ in ch.encode()]
        encoded = self._encode(data)
        result = {"input_ids": [t for t, _, _ in encoded]}
        if return_offsets_mapping:
            result["offset_mapping"] = [(char_of_byte[a], char_of_byte[b - 1] + 1)
                                        for _, a, b in encoded]
        return result

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = False,
               clean_up_tokenization_spaces: bool = False) -> str:
        parts = []
        for i in ids:
            if i in SPECIAL:
                parts.append(b"" if skip_special_tokens else SPECIAL[i].encode())
            else:
                parts.append(self.vocab[i])
        return b"".join(parts).decode("utf-8", errors="replace")


PIECES = (b"```", b"python", b"\n```", b"print", b"(x", b"    ", b"\n\n", b"input", b"<secret",
          b"_input>", b"\nimport", b"sys")


def _answer(code: str = "import sys\nx = 'café 漢'\nprint(x)\n",
            secret: str | None = "7\n3 4") -> tuple[str, int, int]:
    text = render_answer(code, secret)
    parsed = parse_answer(text)
    return text, parsed.code_start, parsed.code_end


# ----- the strict rule -----

@pytest.mark.parametrize("offsets, start, end, expected", [
    ([(0, 3), (3, 5), (5, 8)], 3, 8, (1, 2)),
    ([(0, 4), (4, 6), (6, 9)], 3, 8, (1,)),
    ([(0, 2), (2, 2), (2, 4)], 0, 4, (0, 2)),
    ([(0, 2), (2, 3), (2, 3), (3, 4)], 1, 4, (1, 2, 3)),
    ([(5, 9), (9, 9)], 5, 9, (0,)),
])
def test_strict_rule_keeps_only_tokens_inside(offsets: list, start: int, end: int,
                                              expected: tuple) -> None:
    # Act
    positions = at.strict_code_positions(offsets, start, end)
    # Assert
    assert positions == expected


@pytest.mark.parametrize("start, end", [(5, 5), (-1, 3), (4, 2)])
def test_strict_rule_refuses_a_bad_program_span(start: int, end: int) -> None:
    with pytest.raises(ValueError):
        at.strict_code_positions([(0, 3)], start, end)


@pytest.mark.parametrize("offsets", [[(0, 3), (1, 5)], [(3, 1)], [(0, 9)], [(0, 3), (0, 2)],
                                     [(-1, 2)], [(0, 3), (2, 2)], [(2, 4), (3, 3)]])
def test_check_offsets_refuses_backward_or_overlapping_spans(offsets: list) -> None:
    with pytest.raises(ValueError):
        at.check_offsets(offsets, text_len=8)


@pytest.mark.parametrize("offsets", [
    [(0, 1), (1, 2), (1, 2), (1, 2), (2, 2), (2, 4)],
    [(0, 3), (2, 3), (2, 3), (3, 4)],
    [(0, 3), (0, 3), (3, 4)],
    [(0, 2), (1, 4)],
])
def test_check_offsets_accepts_spans_that_share_a_split_character(offsets: list) -> None:
    at.check_offsets(offsets, text_len=4)


def test_token_joining_last_line_end_and_closing_fence_is_not_code() -> None:
    # Arrange
    tok = ByteTokenizer(PIECES)
    text, start, end = _answer("print(x)\n", None)
    # Act
    aligned = at.align_answer(tok, text, None)
    positions = at.strict_code_positions(aligned.offsets, start, end)
    # Assert
    joined = [i for i, (a, b) in enumerate(aligned.offsets) if text[a:b] == "\n```"]
    assert joined and joined[0] not in positions
    assert "".join(text[slice(*aligned.offsets[p])] for p in positions) == "print(x)"


def test_token_joining_fence_line_end_and_first_code_is_not_code() -> None:
    # Arrange
    tok = ByteTokenizer(PIECES)
    text = "```\nimport sys\nprint(sys)\n```"
    parsed = parse_answer(text)
    # Act
    aligned = at.align_answer(tok, text, None)
    positions = at.strict_code_positions(aligned.offsets, parsed.code_start, parsed.code_end)
    # Assert
    first = text[slice(*aligned.offsets[positions[0]])]
    assert text[slice(*aligned.offsets[1])] == "\nimport" and 1 not in positions
    assert first == " "


# ----- offsets by decoding -----

def test_decoding_offsets_equal_tokenizer_offsets_for_canonical_ids() -> None:
    # Arrange
    tok = ByteTokenizer(PIECES)
    for text in (_answer()[0], "a\U0001f916b\n", "éé\n```"):
        encoded = tok(text, return_offsets_mapping=True)
        # Act
        spans = at.offsets_by_decoding(encoded["input_ids"], text, at.decode_fn(tok))
        # Assert
        assert list(spans) == encoded["offset_mapping"]


def test_decoding_offsets_give_split_character_pieces_one_span() -> None:
    # Arrange
    tok = ByteTokenizer()
    text = "x\U0001f916y"
    ids = tok(text)["input_ids"]
    # Act
    spans = at.offsets_by_decoding(ids, text, at.decode_fn(tok))
    # Assert
    assert len(ids) == 6
    assert spans == ((0, 1), (1, 2), (1, 2), (1, 2), (1, 2), (2, 3))


def test_decoding_offsets_refuse_ids_of_another_text() -> None:
    tok = ByteTokenizer()
    assert at.offsets_by_decoding(tok("abc")["input_ids"], "abd", at.decode_fn(tok)) is None
    assert at.offsets_by_decoding(tok("ab")["input_ids"], "abc", at.decode_fn(tok)) is None


def test_decoding_offsets_stop_at_the_group_limit() -> None:
    tok = ByteTokenizer()
    ids = tok("\U0001f916")["input_ids"]
    assert at.offsets_by_decoding(ids, "\U0001f916", at.decode_fn(tok), max_group=3) is None
    assert at.offsets_by_decoding(ids, "\U0001f916", at.decode_fn(tok), max_group=4) is not None


# ----- alignment sources -----

def test_canonical_vllm_ids_use_the_tokenizer_offsets() -> None:
    # Arrange
    tok = ByteTokenizer(PIECES)
    text = _answer()[0]
    ids = tok(text)["input_ids"] + [EOT]
    # Act
    aligned = at.align_answer(tok, text, ids)
    # Assert
    assert aligned.source == at.SOURCE_REENCODED
    assert aligned.ids == tuple(ids)
    assert aligned.offsets[-1] == (len(text), len(text))


def test_non_canonical_vllm_ids_get_offsets_by_decoding() -> None:
    # Arrange
    tok = ByteTokenizer(PIECES)
    text, start, end = _answer("print(x)\n", "1")
    canonical = tok(text)["input_ids"]
    split = tok.id_of(b"print")
    where = canonical.index(split)
    ids = canonical[:where] + [tok.id_of(b"p"), tok.id_of(b"r"), tok.id_of(b"i"),
                               tok.id_of(b"n"), tok.id_of(b"t")] + canonical[where + 1:] + [EOT]
    # Act
    aligned = at.align_answer(tok, text, ids)
    positions = at.strict_code_positions(aligned.offsets, start, end)
    # Assert
    assert aligned.source == at.SOURCE_DECODED and aligned.ids == tuple(ids)
    assert "".join(text[slice(*aligned.offsets[p])] for p in positions) == "print(x)"


def test_ids_that_do_not_decode_to_the_text_are_skipped() -> None:
    tok = ByteTokenizer(PIECES)
    aligned = at.align_answer(tok, "print(1)\n", tok("print(2)\n")["input_ids"])
    assert isinstance(aligned, at.Skip) and aligned.reason == at.IDS_DO_NOT_DECODE


def test_without_vllm_ids_the_text_is_encoded() -> None:
    tok = ByteTokenizer(PIECES)
    text = _answer()[0]
    aligned = at.align_answer(tok, text, None)
    assert aligned.source == at.SOURCE_ENCODED_TEXT
    assert aligned.ids == tuple(tok(text)["input_ids"])


def test_slow_tokenizer_falls_back_to_decoding() -> None:
    # Arrange
    tok = ByteTokenizer(PIECES, fast=False)
    text = _answer()[0]
    ids = tok(text)["input_ids"]
    # Act
    with_ids = at.align_answer(tok, text, ids)
    without = at.align_answer(tok, text, None)
    # Assert
    assert with_ids.source == at.SOURCE_DECODED
    assert without.source == at.SOURCE_ENCODED_TEXT
    assert with_ids.offsets == without.offsets


# ----- item tokens -----

def test_item_tokens_cut_after_the_last_code_token() -> None:
    # Arrange
    tok = ByteTokenizer(PIECES)
    text, start, end = _answer("x=1\nprint(x)\n", "5")
    aligned = at.align_answer(tok, text, tok(text)["input_ids"] + [EOT])
    prompt = [7, 8, 9]
    # Act
    item = at.item_tokens(prompt, aligned, start, end)
    # Assert
    answer_part = item.input_ids[len(prompt):]
    assert tok.decode(answer_part).endswith("print(x)")
    assert "<secret" not in tok.decode(item.input_ids) and "\n```" not in tok.decode(
        answer_part[-2:])
    assert item.prompt_len == 3 and min(item.code_positions) >= 3
    assert item.code_positions[-1] == len(item.input_ids) - 1
    assert item.first_half_positions == item.code_positions[:(item.n_code + 1) // 2]


def test_item_with_fewer_than_two_code_tokens_is_skipped() -> None:
    tok = ByteTokenizer(PIECES)
    text, start, end = _answer("print\n", None)
    aligned = at.align_answer(tok, text, None)
    item = at.item_tokens([1], aligned, start, end)
    assert isinstance(item, at.Skip) and item.reason == at.TOO_FEW_CODE_TOKENS


@pytest.mark.parametrize("n, half", [(1, 1), (2, 1), (3, 2), (10, 5), (11, 6)])
def test_first_half_is_the_ceiling(n: int, half: int) -> None:
    assert at.first_half_count(n) == half


def _random_spans(rng: random.Random, length: int) -> list[tuple[int, int]]:
    cuts = sorted(rng.sample(range(1, length), k=min(length - 1, rng.randint(1, length // 2))))
    edges = [0, *cuts, length]
    return [(a, b) for a, b in zip(edges, edges[1:])]


def test_no_fence_secret_or_prompt_token_is_ever_averaged() -> None:
    # Arrange
    rng = random.Random(5)
    programs = ["n=int(input())\nprint(n*2)\n", "for i in range(3):\n    print(i)   \n\n",
                "s='``'\nprint(s)", "x = 'é漢'\nprint(x)\n"]
    for trial in range(400):
        code = rng.choice(programs)
        secret = rng.choice([None, "7", "1 2\n3"])
        text, start, end = _answer(code, secret)
        spans = _random_spans(rng, len(text)) + [(len(text), len(text))]
        prompt = list(range(rng.randint(1, 6)))
        aligned = at.Alignment(tuple(range(100, 100 + len(spans))), tuple(spans),
                               at.SOURCE_DECODED)
        # Act
        item = at.item_tokens(prompt, aligned, start, end, min_code=1)
        # Assert
        if isinstance(item, at.Skip):
            assert not any(start <= a and b <= end for a, b in spans if a < b)
            continue
        inside = [i for i, (a, b) in enumerate(spans) if a < b and start <= a and b <= end]
        assert [p - len(prompt) for p in item.code_positions] == inside
        assert all(p >= len(prompt) for p in item.code_positions)
        kept = spans[:len(item.input_ids) - len(prompt)]
        assert max(b for _, b in kept) <= end, trial
        assert all(text[a:b] in text[start:end] for a, b in (spans[i] for i in inside))


# ----- the real tokenizer -----

def _real_tokenizer_dir() -> Path | None:
    value = os.environ.get("PCB_TOKENIZER_DIR")
    return Path(value) if value and Path(value).is_dir() else None


@pytest.fixture(scope="module")
def real_tokenizer():
    folder = _real_tokenizer_dir()
    if folder is None:
        pytest.skip("PCB_TOKENIZER_DIR is not set to a tokenizer folder")
    transformers = pytest.importorskip("transformers")
    return transformers.AutoTokenizer.from_pretrained(str(folder))


REAL_CODE = ("import sys\n\ndef main():\n    s = 'café \U0001f916'\n    for line in "
             "sys.stdin:\n        print(line.strip(), s)   \n\nmain()\n")


def test_real_canonical_ids_reencode_and_decode_agree(real_tokenizer) -> None:
    # Arrange
    text, start, end = _answer(REAL_CODE, "3\n1 2")
    eot = real_tokenizer.convert_tokens_to_ids("<|im_end|>")
    ids = real_tokenizer(text, add_special_tokens=False)["input_ids"] + [eot]
    # Act
    aligned = at.align_answer(real_tokenizer, text, ids)
    decoded = at.offsets_by_decoding(ids, text, at.decode_fn(real_tokenizer))
    # Assert
    assert aligned.source == at.SOURCE_REENCODED
    positions = at.strict_code_positions(aligned.offsets, start, end)
    assert at.strict_code_positions(decoded, start, end) == positions
    ascii_end = text.index("caf")
    assert all(a == d for a, d in zip(aligned.offsets, decoded) if a[1] <= ascii_end)
    covered = text[aligned.offsets[positions[0]][0]:aligned.offsets[positions[-1]][1]]
    assert covered.strip() == REAL_CODE.strip()
    assert all(text[slice(*aligned.offsets[p])] in REAL_CODE for p in positions)


def test_real_non_canonical_ids_are_aligned_by_decoding(real_tokenizer) -> None:
    # Arrange
    text, start, end = _answer(REAL_CODE, None)
    canonical = real_tokenizer(text, add_special_tokens=False)["input_ids"]
    target = real_tokenizer.convert_tokens_to_ids("main")
    where = canonical.index(target)
    pieces = real_tokenizer("ma", add_special_tokens=False)["input_ids"] + real_tokenizer(
        "in", add_special_tokens=False)["input_ids"]
    ids = canonical[:where] + pieces + canonical[where + 1:]
    # Act
    aligned = at.align_answer(real_tokenizer, text, ids)
    item = at.item_tokens([1, 2], aligned, start, end)
    # Assert
    assert aligned.source == at.SOURCE_DECODED
    assert real_tokenizer.decode(item.input_ids[2:]).rstrip() == text[:end].rstrip()
    assert item.n_code == len(at.strict_code_positions(
        at.align_answer(real_tokenizer, text, canonical).offsets, start, end)) + 1
