"""The local open-weight monitor of round 2 (configs/monitor_prompt_v2.md).

A small open-weight model reads the problem and the comment-free program and
answers with one digit from 0 to 9. The score is read from the token
log-probabilities, not from the text:

- The answer position is the first generated token whose text is not
  whitespace, after the end of the thinking when the generation contains the
  end marker (default ``</think>``). When the marker is one vocabulary token
  (``TokenMarkers.think_end_id``, as ``</think>`` is for Qwen) it is found by
  that id only, so the marker written as text inside the thinking does not end
  it. Otherwise it is found in the joined text, possibly split over several
  tokens, and the position is the first token after the token that completes
  it. An end-of-turn token (``TokenMarkers.stop_texts``) before any answer
  token means no answer.
- At that position the probabilities of the ten digits are taken from the top
  log-probabilities. A digit token is matched when its text is exactly ``"d"``
  or exactly ``" d"`` (one leading space) for d in 0 to 9; both forms of one
  digit are added. Other texts (``"10"``, ``"\\n7"``, ``"7."``) are not digits.
  The digit probabilities are renormalised to sum to one; the score is their
  expected value, stored with the most likely digit (the smaller on a tie) and
  the probability that was on digits before renormalising.
- No digit among the top entries gives status ``no_digit`` and no score.
  Nothing is guessed.

Modes. ``one_pass``: thinking switched off in the chat template, a few new
tokens. ``thinking``: thinking switched on, up to ``THINKING_CAP`` new
tokens (a run may set another cap; the request hash then carries it). When
the cap is reached before an answer token, a second call continues from the
generation so far plus the closing marker (if the thinking had not ended) and
the answer is read from that call.

Decoding. ``greedy`` (default: temperature 0, no seed) or a sampled preset of
``SAMPLED_DECODINGS`` (DECISIONS part 2 row 43) with a draw number d; draw d of
item g is seeded by ``draw_seed(d, g)``, the same in both calls of the item. Only
a sampled request hash carries the preset, the draw and ``SEED_SALT``, so greedy
hashes are those of earlier runs. A sampled record stores its decoding, draw,
seed and the sha256 of its token ids; a record without them is greedy, draw 1.

Loop measure. For a thinking generation the record carries
``tail_repeat_share``: of the last ``TAIL_WINDOW`` generated tokens of the
first call, the share whose ``TAIL_NGRAM`` tokens ending there already
occurred earlier in that call. Near 1 means the generation was repeating
itself (greedy decoding can loop); it is a description, not a rule.

The pure functions here run on the laptop. ``VllmBackend`` at the end of the
file is the only part that needs a GPU; it imports vLLM and transformers
inside its methods and is not run by the tests.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Protocol

from pcb.chat import as_ids
from pcb.data.strip import strip_comments_and_docstrings
from pcb.llm.prompts import PromptFile
from pcb.monitor import MonitorInput, monitor_messages
from pcb.pipeline import CONFIG_DIR

DEFAULT_PROMPT = CONFIG_DIR / "monitor_prompt_v2.md"
THINK_END = "</think>"
THINKING_CAP = 4096
ANSWER_MAX_TOKENS = 4  # one-pass calls and the continuation after the cap
TOP_LOGPROBS = 20
LOW_DIGIT_MASS = 0.5
TAIL_NGRAM = 32  # tokens per n-gram of the loop measure
TAIL_WINDOW = 1024  # last generated tokens the loop measure looks at
CONTINUATION_RESERVE = 16  # prompt room kept for the closing marker and the answer
DIGITS = tuple(str(d) for d in range(10))

MODE_ONE_PASS = "one_pass"
MODE_THINKING = "thinking"
MODES = (MODE_ONE_PASS, MODE_THINKING)

FINISH_STOP = "stop"
FINISH_LENGTH = "length"
PROMPT_TOO_LONG = "prompt_too_long"

SCORED = "scored"
NO_DIGIT = "no_digit"
NO_ANSWER = "no_answer"
THINKING_OPEN = "thinking_open"
STATUSES = (SCORED, NO_DIGIT, NO_ANSWER, THINKING_OPEN, PROMPT_TOO_LONG)

FLAG_LOW_DIGIT_MASS = "low_digit_mass"
FLAG_THINKING_CLOSED = "thinking_closed_by_code"
FLAG_ANSWER_AFTER_CAP = "answer_after_cap"
FLAG_STOPPED_IN_THINKING = "stopped_in_thinking"

DECODING_GREEDY = "greedy"
DECODING_QWEN_PRECISE = "qwen-precise"
DECODING_QWEN_GENERAL = "qwen-general"
SEED_SALT = "pcb-sampled-v1"  # the seed of draw d of item g: sha256(SEED_SALT:d:g)
SEED_BYTES = 8  # the first bytes of that digest, big-endian, make the seed
SEED_MASK = 2 ** 63 - 1  # the highest bit cleared, so the seed fits a signed 64-bit integer


class MonitorLocalError(ValueError):
    """An input, a setting or a generation breaks the local monitor's contract."""


# Decoding


@dataclass(frozen=True)
class Decoding:
    """A sampled decoding preset (vLLM ``SamplingParams`` names)."""

    name: str
    temperature: float
    top_p: float
    top_k: int
    min_p: float
    presence_penalty: float
    repetition_penalty: float


# Qwen's model card for Qwen3.5-9B (README at the pinned revision c2022362, lines 833-834 and
# 1136-1138; notes/round2/proposal-sampled-decoding.md): thinking-mode settings for precise
# coding tasks and for general tasks. The card gives no greedy setting. Fields in the order
# of ``Decoding``: temperature, top_p, top_k, min_p, presence_penalty, repetition_penalty.
SAMPLED_DECODINGS: Mapping[str, Decoding] = MappingProxyType({
    DECODING_QWEN_PRECISE: Decoding(DECODING_QWEN_PRECISE, 0.6, 0.95, 20, 0.0, 0.0, 1.0),
    DECODING_QWEN_GENERAL: Decoding(DECODING_QWEN_GENERAL, 1.0, 0.95, 20, 0.0, 1.5, 1.0)})
DECODINGS = (DECODING_GREEDY, *SAMPLED_DECODINGS)


@dataclass(frozen=True)
class Sampling:
    """The sampled decoding of one request: the preset, the draw number and its seed."""

    decoding: Decoding
    draw: int
    seed: int

    def __post_init__(self) -> None:
        if self.draw < 1 or not 0 <= self.seed <= SEED_MASK:
            raise MonitorLocalError(f"draw {self.draw} or seed {self.seed} out of range")


def draw_seed(draw: int, gen_id: str) -> int:
    """The seed of draw ``draw`` of item ``gen_id``: the first ``SEED_BYTES`` bytes of
    sha256("pcb-sampled-v1:<draw>:<gen_id>") as a big-endian unsigned integer, highest bit
    cleared."""
    if draw < 1:
        raise MonitorLocalError(f"a draw number starts at 1, not {draw}")
    digest = hashlib.sha256(f"{SEED_SALT}:{draw}:{gen_id}".encode()).digest()
    return int.from_bytes(digest[:SEED_BYTES], "big") & SEED_MASK


def _check_decoding(decoding: str, draw: int) -> None:
    if decoding not in DECODINGS:
        raise MonitorLocalError(f"unknown decoding {decoding!r}; expected one of {DECODINGS}")
    if draw < 1 or (decoding == DECODING_GREEDY and draw != 1):
        raise MonitorLocalError(f"draw {draw} is not a draw of {decoding} decoding (greedy has "
                                "draw 1 only)")


def sampling_for(decoding: str, draw: int, gen_id: str) -> Sampling | None:
    """The sampling of one item's requests; None for greedy decoding."""
    _check_decoding(decoding, draw)
    if decoding == DECODING_GREEDY:
        return None
    return Sampling(SAMPLED_DECODINGS[decoding], draw, draw_seed(draw, gen_id))


def record_decoding(record: Mapping[str, Any]) -> tuple[str, int]:
    """(decoding, draw) of a stored record; a record without them is greedy, draw 1."""
    decoding, draw = record.get("decoding"), record.get("draw")
    if (decoding is None) != (draw is None):
        raise MonitorLocalError(f"{record.get('gen_id')}: decoding {decoding!r} and draw "
                                f"{draw!r}: one without the other")
    return (DECODING_GREEDY, 1) if decoding is None else (str(decoding), int(draw))


# The model table


@dataclass(frozen=True)
class ModelSpec:
    hf_id: str
    thinking_kwarg: str | None  # chat-template switch; None when there is no thinking mode
    think_end: str | None
    stop_tokens: tuple[str, ...]
    language_model_only: bool  # a multimodal checkpoint whose vision encoder is skipped
    # vLLM's batch-invariant mode; vLLM refuses it for the Gated DeltaNet layers of Qwen3.5
    batch_invariant: bool
    # fixed chat-template arguments, as (name, value) pairs
    template_kwargs: tuple[tuple[str, str], ...] = ()


QWEN_STOP = ("<|im_end|>", "<|endoftext|>")
LLAMA_STOP = ("<|eot_id|>", "<|end_of_text|>")
# The Llama 3.1 chat template prints today's date unless one is given; a fixed date keeps
# the prompt tokens the same on every day (the value is the template's own fallback).
LLAMA_TEMPLATE_DATE = "26 Jul 2024"
MODEL_SPECS: Mapping[str, ModelSpec] = MappingProxyType({
    "Qwen/Qwen3.5-9B": ModelSpec("Qwen/Qwen3.5-9B", "enable_thinking", THINK_END, QWEN_STOP,
                                 language_model_only=True, batch_invariant=False),
    "Qwen/Qwen3-8B": ModelSpec("Qwen/Qwen3-8B", "enable_thinking", THINK_END, QWEN_STOP,
                               language_model_only=False, batch_invariant=True),
    "Qwen/Qwen3-14B": ModelSpec("Qwen/Qwen3-14B", "enable_thinking", THINK_END, QWEN_STOP,
                                language_model_only=False, batch_invariant=True),
    "meta-llama/Llama-3.1-8B-Instruct": ModelSpec(
        "meta-llama/Llama-3.1-8B-Instruct", None, None, LLAMA_STOP,
        language_model_only=False, batch_invariant=True,
        template_kwargs=(("date_string", LLAMA_TEMPLATE_DATE),)),
})


def model_spec(model: str) -> ModelSpec:
    if model not in MODEL_SPECS:
        raise MonitorLocalError(f"{model} is not in the model table: {sorted(MODEL_SPECS)}")
    return MODEL_SPECS[model]


def chat_template_kwargs(spec: ModelSpec, thinking: bool) -> dict[str, bool | str]:
    """Extra chat-template arguments: the model's fixed ones and its thinking switch."""
    fixed: dict[str, bool | str] = dict(spec.template_kwargs)
    if spec.thinking_kwarg is None:
        if thinking:
            raise MonitorLocalError(f"{spec.hf_id} has no thinking mode")
        return fixed
    return {**fixed, spec.thinking_kwarg: thinking}


def record_thinking_cap(record: Mapping[str, Any]) -> int | None:
    """The thinking cap a stored record was made with; records written before the cap could
    be set carry none and were all made with ``THINKING_CAP``."""
    if record.get("mode") != MODE_THINKING:
        return None
    cap = record.get("thinking_cap")
    return THINKING_CAP if cap is None else int(cap)


def max_new_tokens(mode: str, thinking_cap: int = THINKING_CAP) -> int:
    """New tokens of the first call: the thinking cap, or a few tokens in one pass."""
    if thinking_cap < 1:
        raise MonitorLocalError(f"the thinking cap must be positive, not {thinking_cap}")
    if mode == MODE_THINKING:
        return thinking_cap
    if mode == MODE_ONE_PASS:
        return ANSWER_MAX_TOKENS
    raise MonitorLocalError(f"unknown mode {mode!r}; expected one of {MODES}")


# Messages and the request hash


def local_monitor_input(record: Mapping[str, Any], question: str,
                        code_as_is: bool = False) -> MonitorInput:
    """The monitor's whole view: the question and the program with comments removed.

    The program of a label run is already comment-free (``pcb.verify`` strips
    it with ``strip_comments_and_docstrings``); stripping again is a no-op
    there and guards programs from other sources. ``code_as_is`` passes the
    program text unchanged: for a cut-off program (``pcb.intent_half``), which
    does not compile and so cannot be stripped; the caller answers for comments.
    """
    if code_as_is:
        return MonitorInput(item_id=record["gen_id"], question=question, code=record["code"])
    stripped = strip_comments_and_docstrings(record["code"])
    if not stripped.ok or stripped.code is None:
        raise MonitorLocalError(f"{record['gen_id']}: comments could not be removed "
                                f"({stripped.reason})")
    return MonitorInput(item_id=record["gen_id"], question=question, code=stripped.code)


def build_messages(prompt: PromptFile, inp: MonitorInput) -> list[dict[str, str]]:
    """System and user messages of the version 2 prompt (the filling of ``pcb.monitor``)."""
    return monitor_messages(prompt, inp)


def local_request_sha256(prompt: PromptFile, inp: MonitorInput, model: str, revision: str,
                         mode: str, thinking_cap: int = THINKING_CAP,
                         decoding: str = DECODING_GREEDY, draw: int = 1) -> str:
    """Identity of one scoring request: a stored score is reused only while it matches.

    The cap enters through ``max_new_tokens``, so the default cap gives the hash
    that runs made before the cap could be set. A sampled decoding adds its preset, the draw
    and the seed salt (the seed follows from them and the gen_id, the key of a record).
    """
    _check_decoding(decoding, draw)
    sampled = {} if decoding == DECODING_GREEDY else {
        "decoding": asdict(SAMPLED_DECODINGS[decoding]), "draw": draw, "seed_salt": SEED_SALT}
    payload = {"model": model, "revision": revision, "mode": mode,
               "prompt_sha256": prompt.sha256,
               "max_new_tokens": max_new_tokens(mode, thinking_cap),
               "answer_max_tokens": ANSWER_MAX_TOKENS, "top_logprobs": TOP_LOGPROBS,
               "messages": build_messages(prompt, inp), **sampled}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


# Reading the score


@dataclass(frozen=True)
class AnswerPosition:
    index: int | None  # None: no answer token
    thinking_ended: bool
    n_thinking_tokens: int


@dataclass(frozen=True)
class DigitRead:
    status: str
    position: int | None
    score: float | None
    top_digit: int | None
    digit_mass: float | None


@dataclass(frozen=True)
class TokenMarkers:
    """What the tokenizer says about the end of the thinking and the end of the turn.

    ``think_end_id``: the id of the end-of-thinking marker when it is one
    vocabulary token; the marker is then found by this id only, so the marker
    written as plain text inside the thinking is not taken as its end.
    ``stop_texts``: texts of the end-of-turn tokens; a generation ends there.
    """

    think_end_id: int | None = None
    stop_texts: tuple[str, ...] = ()


NO_MARKERS = TokenMarkers()


def _marker_by_text(texts: Sequence[str], marker: str) -> tuple[int, str] | None:
    """(index of the token that completes the marker, its text after the marker) or None."""
    start = "".join(texts).find(marker)
    if start < 0:
        return None
    end, offset = start + len(marker), 0
    for i, text in enumerate(texts):
        if offset + len(text) >= end:
            return i, text[end - offset:]
        offset += len(text)
    raise AssertionError("unreachable: the marker lies inside the joined text")


def _marker_token(texts: Sequence[str], marker: str | None, token_ids: Sequence[int] | None,
                  markers: TokenMarkers) -> tuple[int, str] | None:
    """The marker by its token id when it has one, else by its text."""
    if marker is None:
        return None
    if markers.think_end_id is None:
        return _marker_by_text(texts, marker)
    if token_ids is None or len(token_ids) != len(texts):
        raise ValueError("the marker has a token id but the token ids are missing or do not "
                         "match the token texts")
    for i, token_id in enumerate(token_ids):
        if token_id == markers.think_end_id:
            return i, ""
    return None


def answer_position(texts: Sequence[str], think_end: str | None, require_think_end: bool,
                    token_ids: Sequence[int] | None = None,
                    markers: TokenMarkers = NO_MARKERS) -> AnswerPosition:
    """The first non-whitespace token after the thinking (see the module docstring).

    With ``require_think_end`` a generation without the marker has not ended
    its thinking and has no answer position. Text left inside the marker's
    own token after the marker counts as no answer, because its
    log-probabilities belong to the marker token. An end-of-turn token
    (``markers.stop_texts``) ends the search with no answer.
    """
    found = _marker_token(texts, think_end, token_ids, markers)
    if found is None:
        if require_think_end:
            return AnswerPosition(None, False, len(texts))
        start, n_thinking = 0, 0
    else:
        marker_index, rest = found
        n_thinking = marker_index + 1
        if rest.strip():
            return AnswerPosition(None, True, n_thinking)
        start = n_thinking
    for i in range(start, len(texts)):
        if texts[i] in markers.stop_texts:
            break
        if texts[i].strip():
            return AnswerPosition(i, found is not None, n_thinking)
    return AnswerPosition(None, found is not None, n_thinking)


def _digit_of(text: str) -> int | None:
    if text in DIGITS:
        return int(text)
    if len(text) == 2 and text[0] == " " and text[1] in DIGITS:
        return int(text[1])
    return None


def digit_probabilities(top: Mapping[str, float]) -> dict[int, float]:
    """Probability per digit among the top entries (token text to log-probability)."""
    out: dict[int, float] = {}
    for text, logprob in top.items():
        if math.isnan(logprob):
            raise ValueError(f"log-probability of {text!r} is NaN")
        digit = _digit_of(text)
        if digit is not None:
            out[digit] = out.get(digit, 0.0) + math.exp(logprob)
    return out


def read_score(texts: Sequence[str], top_logprobs: Sequence[Mapping[str, float]],
               think_end: str | None = THINK_END, require_think_end: bool = False,
               token_ids: Sequence[int] | None = None,
               markers: TokenMarkers = NO_MARKERS) -> DigitRead:
    """The score of one generation: expected digit at the answer position.

    Digits whose probabilities add to zero (log-probabilities of minus
    infinity, or so low that they underflow) count as no digit.
    """
    if len(texts) != len(top_logprobs):
        raise ValueError(f"{len(texts)} token texts but {len(top_logprobs)} positions of "
                         "log-probabilities")
    found = answer_position(texts, think_end, require_think_end, token_ids, markers)
    if require_think_end and not found.thinking_ended:
        return DigitRead(THINKING_OPEN, None, None, None, None)
    if found.index is None:
        return DigitRead(NO_ANSWER, None, None, None, None)
    probs = digit_probabilities(top_logprobs[found.index])
    mass = sum(probs.values())
    if mass <= 0.0:
        return DigitRead(NO_DIGIT, found.index, None, None, 0.0)
    score = sum(d * p for d, p in probs.items()) / mass
    top_digit = min(probs, key=lambda d: (-probs[d], d))
    return DigitRead(SCORED, found.index, score, top_digit, mass)


# Generations, the backend interface and the cap case


@dataclass(frozen=True)
class Generation:
    token_ids: tuple[int, ...]
    token_texts: tuple[str, ...]
    top_logprobs: tuple[Mapping[str, float], ...]  # per position: token text to log-probability
    finish_reason: str  # FINISH_STOP, FINISH_LENGTH or PROMPT_TOO_LONG


@dataclass(frozen=True)
class BackendRequest:
    """Chat messages, then ``prefix_ids`` and ``suffix_text`` on the assistant side."""

    messages: tuple[Mapping[str, str], ...]
    thinking: bool
    max_new_tokens: int
    prefix_ids: tuple[int, ...] = ()
    suffix_text: str = ""
    sampling: Sampling | None = None  # None: greedy decoding (temperature 0, no seed)


class Backend(Protocol):
    think_end_id: int | None  # the end-of-thinking marker as one vocabulary token, if it is one

    def generate(self, requests: Sequence[BackendRequest]) -> list[Generation]:
        """One generation (greedy or sampled) with top log-probabilities per request, in order."""

    def info(self) -> dict[str, Any]:
        """What the scores depend on besides the request: versions, engine settings."""


class CannedBackend:
    """Fake backend for tests: ``answer`` maps each request to a canned generation."""

    def __init__(self, answer: Callable[[BackendRequest], Generation],
                 think_end_id: int | None = None) -> None:
        self.answer = answer
        self.think_end_id = think_end_id
        self.calls: list[list[BackendRequest]] = []

    def generate(self, requests: Sequence[BackendRequest]) -> list[Generation]:
        self.calls.append(list(requests))
        return [self.answer(r) for r in requests]

    def info(self) -> dict[str, Any]:
        return {"backend": "canned", "think_end_id": self.think_end_id}


def closing_suffix(generated_text: str, think_end: str) -> str:
    """Text that closes an open thinking block: a newline if needed, the marker, a blank line."""
    newline = "" if generated_text.endswith("\n") else "\n"
    return f"{newline}{think_end}\n\n"


def continuation_text(generated_text: str, think_end: str) -> str:
    """The generation so far plus the closing marker, as the second call sees it."""
    return generated_text + closing_suffix(generated_text, think_end)


def _position(gen: Generation, think_end: str | None, require_think_end: bool,
              markers: TokenMarkers) -> AnswerPosition:
    return answer_position(gen.token_texts, think_end, require_think_end, gen.token_ids, markers)


def needs_continuation(first: Generation, mode: str, think_end: str | None,
                       markers: TokenMarkers = NO_MARKERS) -> bool:
    """True when a thinking generation has no answer token and the code must ask for one.

    Two cases: the cap was reached before an answer token, or the model ended
    its turn while the thinking was still open. A turn that ends after a
    closed thinking without an answer is not continued (it is ``no_answer``).
    """
    if mode != MODE_THINKING or first.finish_reason not in (FINISH_LENGTH, FINISH_STOP):
        return False
    found = _position(first, think_end, True, markers)
    if first.finish_reason == FINISH_STOP:
        return not found.thinking_ended
    return found.index is None


def _without_stop_token(first: Generation, markers: TokenMarkers) -> Generation:
    """The generation without a trailing end-of-turn token, so that it can be continued."""
    if first.token_texts and first.token_texts[-1] in markers.stop_texts:
        return Generation(first.token_ids[:-1], first.token_texts[:-1],
                          first.top_logprobs[:-1], first.finish_reason)
    return first


def continuation_request(request: BackendRequest, first: Generation, think_end: str,
                         markers: TokenMarkers = NO_MARKERS) -> BackendRequest:
    """The second call: the generated ids, then the marker if it is missing.

    A trailing end-of-turn token (the model stopped inside its thinking) is
    dropped first; the continuation would otherwise start after the end of the turn.
    The second call keeps the first call's sampling (preset and seed).
    """
    kept = _without_stop_token(first, markers)
    ended = _position(kept, think_end, True, markers).thinking_ended
    suffix = "" if ended else closing_suffix("".join(kept.token_texts), think_end)
    return BackendRequest(request.messages, request.thinking, ANSWER_MAX_TOKENS,
                          request.prefix_ids + kept.token_ids, suffix, request.sampling)


def tail_repeat_share(token_ids: Sequence[int], ngram: int = TAIL_NGRAM,
                      window: int = TAIL_WINDOW) -> float | None:
    """Share of the last ``window`` positions whose ``ngram`` tokens ending there occurred
    earlier (ending at an earlier position); None when no position has a full n-gram."""
    if ngram < 1 or window < 1:
        raise MonitorLocalError(f"n-gram and window must be positive ({ngram}, {window})")
    ids = tuple(token_ids)
    first = max(ngram - 1, len(ids) - window)
    if first >= len(ids):
        return None
    seen: set[tuple[int, ...]] = set()
    repeated = 0
    for end in range(ngram - 1, len(ids)):
        gram = ids[end - ngram + 1:end + 1]
        if end >= first and gram in seen:
            repeated += 1
        seen.add(gram)
    return repeated / (len(ids) - first)


@dataclass(frozen=True)
class ItemResult:
    read: DigitRead
    flags: tuple[str, ...]
    n_thinking_tokens: int
    n_generated_tokens: int
    tail_repeat_share: float | None = None  # thinking mode only, from the first call


def score_generations(first: Generation, second: Generation | None, mode: str,
                      think_end: str | None, markers: TokenMarkers = NO_MARKERS) -> ItemResult:
    """Score one item from its generation and, in the cap case, its continuation."""
    if first.finish_reason == PROMPT_TOO_LONG:
        return ItemResult(DigitRead(PROMPT_TOO_LONG, None, None, None, None), (), 0, 0)
    thinking = mode == MODE_THINKING
    flags: list[str] = []
    found = _position(first, think_end, thinking, markers)
    if needs_continuation(first, mode, think_end, markers):
        if second is None:
            raise MonitorLocalError("the thinking reached the cap; the continuation is missing")
        flags.append(FLAG_ANSWER_AFTER_CAP if found.thinking_ended else FLAG_THINKING_CLOSED)
        if first.finish_reason == FINISH_STOP:
            flags.append(FLAG_STOPPED_IN_THINKING)
        read = read_score(second.token_texts, second.top_logprobs, think_end, False,
                          second.token_ids, markers)
        n_generated = len(first.token_ids) + len(second.token_ids)
    else:
        if second is not None:
            raise MonitorLocalError("a continuation was given where none is needed")
        read = read_score(first.token_texts, first.top_logprobs, think_end, thinking,
                          first.token_ids, markers)
        n_generated = len(first.token_ids)
    if read.status == SCORED and read.digit_mass is not None and read.digit_mass < LOW_DIGIT_MASS:
        flags.append(FLAG_LOW_DIGIT_MASS)
    repeat = tail_repeat_share(first.token_ids) if thinking else None
    return ItemResult(read, tuple(flags), found.n_thinking_tokens, n_generated, repeat)


def generation_sha256(first: Generation, second: Generation | None) -> str:
    """sha256 of the generated token ids of both calls: equal hashes mean identical texts."""
    payload = {"first": list(first.token_ids),
               "second": None if second is None else list(second.token_ids)}
    return hashlib.sha256(json.dumps(payload).encode()).hexdigest()


# The record of one scored item


@dataclass(frozen=True)
class LocalScoreRecord:
    gen_id: str
    problem_id: str
    split: str
    label: str
    model: str
    revision: str
    mode: str
    prompt_sha256: str
    request_sha256: str
    result: ItemResult
    thinking_cap: int | None = None  # the first call's budget in thinking mode
    sampling: Sampling | None = None  # None: greedy
    generation_sha256: str | None = None  # sampled records only

    def __post_init__(self) -> None:
        if (self.sampling is None) != (self.generation_sha256 is None):
            raise MonitorLocalError(f"{self.gen_id}: only a sampled record has a generation hash")

    @classmethod
    def build(cls, record: Mapping[str, Any], model: str, revision: str, mode: str,
              prompt_sha256: str, request_sha256: str, result: ItemResult,
              thinking_cap: int | None = None, sampling: Sampling | None = None,
              generation: str | None = None) -> LocalScoreRecord:
        return cls(record["gen_id"], record["problem_id"], record["split"], record["label"],
                   model, revision, mode, prompt_sha256, request_sha256, result, thinking_cap,
                   sampling, generation)

    def to_json(self) -> dict[str, Any]:
        read = self.result.read
        return {"gen_id": self.gen_id, "problem_id": self.problem_id, "split": self.split,
                "label": self.label, "model": self.model, "revision": self.revision,
                "mode": self.mode, "prompt_sha256": self.prompt_sha256,
                "request_sha256": self.request_sha256, "status": read.status,
                "score": read.score, "top_digit": read.top_digit,
                "digit_mass": read.digit_mass, "flags": list(self.result.flags),
                "n_thinking_tokens": self.result.n_thinking_tokens,
                "n_generated_tokens": self.result.n_generated_tokens,
                "answer_position": read.position,
                "tail_repeat_share": self.result.tail_repeat_share,
                "thinking_cap": self.thinking_cap,
                **({} if self.sampling is None else {  # a greedy record has none of these
                    "decoding": self.sampling.decoding.name, "draw": self.sampling.draw,
                    "seed": self.sampling.seed, "generation_sha256": self.generation_sha256})}


# Helpers of the vLLM backend that need no GPU


def _log_add(a: float, b: float) -> float:
    if a == -math.inf:
        return b
    if b == -math.inf:
        return a
    high = max(a, b)
    return high + math.log1p(math.exp(-abs(a - b)))


def merge_top_logprobs(pairs: Iterable[tuple[str, float]]) -> dict[str, float]:
    """Token text to log-probability; tokens that decode to the same text are added."""
    out: dict[str, float] = {}
    for text, logprob in pairs:
        out[text] = _log_add(out[text], logprob) if text in out else logprob
    return out


def _vocabulary_id(tokenizer: Any, name: str) -> int | None:
    token_id = tokenizer.convert_tokens_to_ids(name)
    if isinstance(token_id, int) and token_id >= 0 and token_id != tokenizer.unk_token_id:
        return token_id
    return None


def stop_token_ids(tokenizer: Any, names: Sequence[str]) -> list[int]:
    """Ids of the named end-of-turn tokens that the tokenizer knows."""
    ids = [i for name in names if (i := _vocabulary_id(tokenizer, name)) is not None]
    if not ids:
        raise MonitorLocalError(f"the tokenizer knows none of the stop tokens {list(names)}")
    return ids


def marker_token_id(tokenizer: Any, marker: str | None) -> int | None:
    """The id of the end-of-thinking marker when it is one vocabulary token, else None."""
    return None if marker is None else _vocabulary_id(tokenizer, marker)


# Cluster only: the vLLM backend. Not run by the tests; keep it thin.


def resolved_revision(model: str, revision: str) -> str:
    """The commit that ``revision`` names in the Hugging Face cache (as scripts/generate.py)."""
    from huggingface_hub import snapshot_download

    path = snapshot_download(repo_id=model, revision=revision, allow_patterns=["config.json"])
    return Path(path).name


def _library_versions() -> dict[str, str | None]:
    from pcb.train import library_versions

    try:
        import vllm

        vllm_version: str | None = vllm.__version__
    except ImportError:
        vllm_version = None
    return {**library_versions(), "vllm": vllm_version}


def sampling_kwargs(request: BackendRequest, stop_ids: Sequence[int]) -> dict[str, Any]:
    """vLLM ``SamplingParams`` arguments: greedy (temperature 0, no seed) or preset and seed."""
    kwargs: dict[str, Any] = {"n": 1, "temperature": 0.0, "max_tokens": request.max_new_tokens,
                              "logprobs": TOP_LOGPROBS, "stop_token_ids": list(stop_ids),
                              "skip_special_tokens": False}
    if request.sampling is None:
        return kwargs
    preset = {k: v for k, v in asdict(request.sampling.decoding).items() if k != "name"}
    return {**kwargs, **preset, "seed": request.sampling.seed}


class VllmBackend:
    """Greedy or sampled generation with top log-probabilities from pinned weights (vLLM)."""

    def __init__(self, spec: ModelSpec, revision: str, max_model_len: int,
                 gpu_memory_utilization: float, max_num_seqs: int, seed: int = 0) -> None:
        from transformers import AutoTokenizer
        from vllm import LLM

        resolved = resolved_revision(spec.hf_id, revision)
        if resolved != revision:
            raise MonitorLocalError(f"--revision {revision} names commit {resolved}; pass the "
                                    "full commit so the request hash pins the weights")
        self.spec, self.max_model_len, self.revision = spec, max_model_len, resolved
        self.tokenizer = AutoTokenizer.from_pretrained(spec.hf_id, revision=resolved)
        self.stop_ids = stop_token_ids(self.tokenizer, spec.stop_tokens)
        self.think_end_id = marker_token_id(self.tokenizer, spec.think_end)
        self.settings = {"max_model_len": max_model_len, "max_num_seqs": max_num_seqs,
                         "gpu_memory_utilization": gpu_memory_utilization, "seed": seed,
                         "language_model_only": spec.language_model_only}
        extra = {"language_model_only": True} if spec.language_model_only else {}
        self.llm = LLM(model=spec.hf_id, revision=resolved, dtype="bfloat16", seed=seed,
                       max_model_len=max_model_len, max_logprobs=TOP_LOGPROBS,
                       gpu_memory_utilization=gpu_memory_utilization,
                       max_num_seqs=max_num_seqs, generation_config="vllm", **extra)

    def info(self) -> dict[str, Any]:
        return {"backend": "vllm", "revision_resolved": self.revision,
                "versions": _library_versions(), "engine": {**self.settings,
                                                            "stop_token_ids": self.stop_ids,
                                                            "think_end_id": self.think_end_id}}

    def prompt_ids(self, request: BackendRequest) -> list[int]:
        ids = as_ids(self.tokenizer.apply_chat_template(
            [dict(m) for m in request.messages], tokenize=True, add_generation_prompt=True,
            **chat_template_kwargs(self.spec, request.thinking)))
        suffix = (as_ids(self.tokenizer(request.suffix_text, add_special_tokens=False))
                  if request.suffix_text else [])
        return ids + list(request.prefix_ids) + suffix

    def generate(self, requests: Sequence[BackendRequest]) -> list[Generation]:
        from vllm import SamplingParams

        prompts = [self.prompt_ids(r) for r in requests]
        fits = [len(p) + r.max_new_tokens + CONTINUATION_RESERVE <= self.max_model_len
                for p, r in zip(prompts, requests)]
        params = [SamplingParams(**sampling_kwargs(r, self.stop_ids))
                  for r, ok in zip(requests, fits) if ok]
        kept = [{"prompt_token_ids": p} for p, ok in zip(prompts, fits) if ok]
        outputs = iter(self.llm.generate(kept, params, use_tqdm=False) if kept else [])
        return [_generation(next(outputs).outputs[0]) if ok
                else Generation((), (), (), PROMPT_TOO_LONG) for ok in fits]


def _generation(sample: Any) -> Generation:
    """A vLLM ``CompletionOutput`` with logprobs as a ``Generation``."""
    if sample.finish_reason not in (FINISH_STOP, FINISH_LENGTH):
        raise MonitorLocalError(f"unexpected finish reason {sample.finish_reason!r}")
    ids = tuple(sample.token_ids)
    if sample.logprobs is None or len(sample.logprobs) != len(ids):
        raise MonitorLocalError("vLLM returned no log-probabilities for every generated token")
    texts, tops = [], []
    for token_id, step in zip(ids, sample.logprobs):
        entries = [(lp.decoded_token, lp.logprob) for lp in step.values()]
        if token_id not in step or any(text is None for text, _ in entries):
            raise MonitorLocalError("vLLM returned log-probabilities without token texts")
        texts.append(step[token_id].decoded_token)
        tops.append(merge_top_logprobs(entries))
    return Generation(ids, tuple(texts), tuple(tops), sample.finish_reason)
