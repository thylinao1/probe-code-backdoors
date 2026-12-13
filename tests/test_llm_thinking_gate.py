"""Per-call thinking mode, the rate-limit budget, the shared pause and the gate (no network)."""

from __future__ import annotations

import threading
from collections.abc import Sequence
from pathlib import Path

import pytest
from test_llm_client import ENV, MSGS, FakeBackend, _client, _reply

from pcb.llm import models
from pcb.llm.client import (
    RATE_LIMIT_BACKOFF_SECONDS,
    RATE_LIMIT_MAX_ATTEMPTS,
    ChatResult,
    GatedClient,
    Message,
    RateLimiter,
    RetriesExhausted,
    SoclaasClient,
    TransientError,
    cache_key,
    canonical_messages,
    rate_limit_backoff_seconds,
)

# Computed with the code before per-call thinking existed (24 Nov 2026): glm,
# twin task, model id x-test-1, MSGS, 32768 max tokens, temperature 0.
PINNED_KEY = "0bef25abb35200f45d19e1a832885211a3d224ae0b8ed794fa292077673d8660"
WAIT_S = 5.0  # upper bound for a thread event in these tests; never reached when they pass
GRACE_S = 0.2


def _rate_limited(retry_after: float | None = None) -> TransientError:
    return TransientError("rate_limit", "HTTP 429: dispatch queue wait expired", retry_after)


class FakeClock:
    def __init__(self, now: float = 100.0) -> None:
        self.now, self.slept = now, []

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)
        self.now += seconds


def _quick(backend: FakeBackend, tmp_path: Path) -> SoclaasClient:
    """A client whose limiter runs on a fake clock, so a pause never sleeps for real."""
    clock = FakeClock()
    sleeps: list[float] = []
    client = SoclaasClient(backend, models.TASK_TWIN, tmp_path,
                           limiter=RateLimiter(1e6, clock=clock, sleep=clock.sleep),
                           sleep=sleeps.append, env=ENV)
    client.sleeps = sleeps  # type: ignore[attr-defined]
    return client


# --- per-call thinking -------------------------------------------------------------

def test_cache_key_of_the_task_mode_is_unchanged() -> None:
    canon = canonical_messages(MSGS)
    for mode in (models.thinking_for(models.TASK_TWIN, "glm"), "on"):
        assert cache_key(models.resolve("glm", mode, ENV), canon, 32768, 0.0) == PINNED_KEY
    off = cache_key(models.resolve("glm", "off", ENV), canon, 32768, 0.0)
    assert off != PINNED_KEY


def test_client_keys_same_for_none_and_on_and_differ_for_off(tmp_path: Path) -> None:
    backend = FakeBackend(_reply("thought"), _reply("fast"))
    client = _client(backend, tmp_path)
    first = client.chat("glm", MSGS, max_tokens=32768)
    assert [p.stem for p in tmp_path.rglob("*.json")] == [PINNED_KEY]
    again = client.chat("glm", MSGS, max_tokens=32768, thinking="on")
    assert again.cached and again.text == "thought" and first.thinking == "on"
    off = client.chat("glm", MSGS, max_tokens=32768, thinking="off")
    assert not off.cached and off.text == "fast" and off.thinking == "off"
    assert backend.calls[1][4] == {"reasoning_effort": "low"} and backend.calls[0][4] == {}
    assert len(list(tmp_path.rglob("*.json"))) == 2


def test_on_and_off_keys_differ_for_every_alias_that_can_turn_off() -> None:
    env = {**ENV, "SOCLAAS_QWENFLASH_MODEL": "x-test-3"}
    canon = canonical_messages(MSGS)
    for alias in models.MODELS:
        if not models.can_turn_thinking_off(alias):
            continue
        keys = {cache_key(models.resolve(alias, mode, env), canon, 10, 0.0)
                for mode in models.THINKING_MODES}
        assert len(keys) == 2, alias


def test_thinking_off_is_refused_for_an_alias_that_always_thinks(tmp_path: Path) -> None:
    client = _client(FakeBackend(_reply()), tmp_path)
    with pytest.raises(models.ModelConfigError, match="cannot turn thinking off"):
        client.chat("minimax", MSGS, max_tokens=10, thinking="off")
    with pytest.raises(models.ModelConfigError, match="thinking must be"):
        client.chat("glm", MSGS, max_tokens=10, thinking="maybe")
    assert not models.can_turn_thinking_off("minimax") and models.can_turn_thinking_off("glm")


def test_is_cached(tmp_path: Path) -> None:
    client = _client(FakeBackend(_reply()), tmp_path)
    assert not client.is_cached("glm", MSGS, max_tokens=10)
    client.chat("glm", MSGS, max_tokens=10)
    assert client.is_cached("glm", MSGS, max_tokens=10)
    assert client.is_cached("glm", MSGS, max_tokens=10, thinking="on")
    assert not client.is_cached("glm", MSGS, max_tokens=10, thinking="off")
    assert not _client(FakeBackend(), None).is_cached("glm", MSGS, max_tokens=10)


# --- rate-limit budget -----------------------------------------------------------------

def test_rate_limit_backoff_steps() -> None:
    assert [rate_limit_backoff_seconds(n) for n in range(1, 8)] == [
        15.0, 30.0, 60.0, 120.0, 180.0, 180.0, 180.0]
    assert rate_limit_backoff_seconds(1, 40.0) == 40.0
    assert rate_limit_backoff_seconds(6, 300.0) == 300.0
    assert rate_limit_backoff_seconds(6, 5.0) == 180.0


def test_rate_limit_has_its_own_longer_budget(tmp_path: Path) -> None:
    backend = FakeBackend(*[_rate_limited()] * RATE_LIMIT_MAX_ATTEMPTS)
    client = _quick(backend, tmp_path)
    with pytest.raises(RetriesExhausted, match="12 attempts failed \\(12 rate limited\\)"):
        client.chat("glm", MSGS, max_tokens=10)
    assert len(backend.calls) == 12
    steps = list(RATE_LIMIT_BACKOFF_SECONDS)
    assert client.sleeps == steps + [steps[-1]] * (12 - 1 - len(steps))


def test_eleven_rate_limits_then_success(tmp_path: Path) -> None:
    backend = FakeBackend(*[_rate_limited()] * 11, _reply("ok"))
    result = _quick(backend, tmp_path).chat("glm", MSGS, max_tokens=10)
    assert result.text == "ok" and result.attempts == 12


def test_the_two_budgets_are_counted_separately(tmp_path: Path) -> None:
    server = TransientError("server_error", "HTTP 502")
    script = [server, _rate_limited(), server, _rate_limited(), server, server,
              *[_rate_limited()] * 9, _reply("ok")]
    client = _quick(FakeBackend(*script), tmp_path)
    result = client.chat("glm", MSGS, max_tokens=10)
    assert result.attempts == 16  # 4 other errors and 11 rate limits, both under budget
    assert client.sleeps[:4] == [2.0, 15.0, 4.0, 30.0]


def test_other_errors_keep_five_attempts_between_rate_limits(tmp_path: Path) -> None:
    server = TransientError("timeout", "slow")
    script = [_rate_limited(), server, server, _rate_limited(), server, server, server]
    backend = FakeBackend(*script)
    with pytest.raises(RetriesExhausted, match="7 attempts failed \\(2 rate limited\\)"):
        _quick(backend, tmp_path).chat("glm", MSGS, max_tokens=10)
    assert len(backend.calls) == 7


def test_retry_after_larger_than_the_step_is_honoured(tmp_path: Path) -> None:
    client = _quick(FakeBackend(_rate_limited(retry_after=400.0), _reply()), tmp_path)
    client.chat("glm", MSGS, max_tokens=10)
    assert client.sleeps == [400.0]


# --- shared pause -------------------------------------------------------------------------

def test_pause_moves_the_next_slot() -> None:
    clock = FakeClock()
    limiter = RateLimiter(20, clock=clock, sleep=clock.sleep)
    limiter.acquire()  # next slot at 103
    limiter.pause(15.0)  # next slot at 115
    limiter.acquire()
    assert clock.slept == [15.0] and clock.now == 115.0
    limiter.pause(1.0)  # 116 is earlier than the next slot at 118: no change
    limiter.acquire()
    assert clock.slept == [15.0, 3.0]


def test_pause_from_many_threads_keeps_the_latest() -> None:
    clock = FakeClock()
    limiter = RateLimiter(20, clock=clock, sleep=clock.sleep)
    threads = [threading.Thread(target=limiter.pause, args=(float(s),)) for s in range(1, 41)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(WAIT_S)
    limiter.acquire()
    assert clock.slept == [40.0]


def test_a_slot_reserved_before_a_pause_is_not_used_inside_it() -> None:
    # Arrange: the sleeping thread holds the slot at 103 when another thread pauses until 130
    clock = FakeClock()
    holder: list[RateLimiter] = []

    def sleep(seconds: float) -> None:
        if not clock.slept:
            holder[0].pause(30.0)
        clock.sleep(seconds)

    limiter = RateLimiter(20, clock=clock, sleep=sleep)
    holder.append(limiter)
    limiter.acquire()  # sends at 100, next slot at 103
    # Act
    limiter.acquire()  # reserves 103, is paused while it waits, then takes the slot at 130
    # Assert
    assert clock.slept == [3.0, 27.0] and clock.now == 130.0
    limiter.acquire()
    assert clock.now == 133.0


class RecordingLimiter(RateLimiter):
    def __init__(self) -> None:
        clock = FakeClock()
        super().__init__(1e6, clock=clock, sleep=clock.sleep)
        self.pauses: list[float] = []

    def pause(self, seconds: float) -> None:
        self.pauses.append(seconds)
        super().pause(seconds)


def test_client_pauses_the_shared_limiter_on_rate_limit_only(tmp_path: Path) -> None:
    limiter = RecordingLimiter()
    backend = FakeBackend(_rate_limited(), TransientError("timeout", "slow"), _rate_limited(),
                          _reply())
    sleeps: list[float] = []
    client = SoclaasClient(backend, models.TASK_TWIN, tmp_path, limiter=limiter,
                           sleep=sleeps.append, env=ENV)
    client.chat("glm", MSGS, max_tokens=10)
    assert limiter.pauses == [15.0, 30.0] and sleeps == [15.0, 2.0, 30.0]


# --- gate ----------------------------------------------------------------------------------

class BlockingInner:
    """Thinking-on calls wait for ``release``; counts how many are inside at once."""

    def __init__(self, cached: frozenset[str] = frozenset()) -> None:
        self.release = threading.Event()
        self.cond = threading.Condition()
        self.inside = self.most_inside = self.finished = 0
        self.cached = cached

    def is_cached(self, alias: str, messages: Sequence[Message], *, max_tokens: int,
                  temperature: float = 0.0, thinking: str | None = None) -> bool:
        return messages[0]["content"] in self.cached

    def chat(self, alias: str, messages: Sequence[Message], *, max_tokens: int,
             temperature: float = 0.0, thinking: str | None = None) -> ChatResult:
        blocks = thinking != "off" and messages[0]["content"] not in self.cached
        with self.cond:
            self.inside += 1
            self.most_inside = max(self.most_inside, self.inside)
            self.cond.notify_all()
        if blocks:
            self.release.wait(WAIT_S)
        with self.cond:
            self.inside -= 1
            self.finished += 1
            self.cond.notify_all()
        return ChatResult("glm", "id", "served", thinking or "on", "ok", "stop", False,
                          1, 1, 0, 0, False, 1)

    def wait_inside(self, count: int) -> bool:
        with self.cond:
            return self.cond.wait_for(lambda: self.inside >= count, WAIT_S)

    def wait_finished(self, count: int) -> bool:
        with self.cond:
            return self.cond.wait_for(lambda: self.finished >= count, WAIT_S)


def _start(gate: GatedClient, thinking: str | None, content: str = "x") -> threading.Thread:
    messages = [{"role": "user", "content": content}]
    thread = threading.Thread(target=gate.chat, args=("glm", messages),
                              kwargs={"max_tokens": 10, "thinking": thinking})
    thread.start()
    return thread


def test_gate_limits_thinking_calls() -> None:
    inner = BlockingInner()
    gate = GatedClient(inner, models.TASK_TWIN, slots=2)
    threads = [_start(gate, "on" if i % 2 else None) for i in range(6)]
    assert inner.wait_inside(2)
    threading.Event().wait(GRACE_S)  # time for a third call to get in if the gate leaked
    assert inner.inside == 2 and inner.most_inside == 2 and inner.finished == 0
    inner.release.set()
    for thread in threads:
        thread.join(WAIT_S)
    assert inner.finished == 6 and inner.most_inside == 2


def test_thinking_off_and_cached_calls_pass_a_full_gate() -> None:
    inner = BlockingInner(cached=frozenset({"cached"}))
    gate = GatedClient(inner, models.TASK_TWIN, slots=1)
    holder = _start(gate, "on")
    assert inner.wait_inside(1)
    passers = [_start(gate, "off") for _ in range(3)] + [_start(gate, "on", "cached")]
    assert inner.wait_finished(4)  # all four went through while the slot is held
    assert inner.inside == 1
    inner.release.set()
    for thread in [holder, *passers]:
        thread.join(WAIT_S)
    assert inner.finished == 5


def test_gate_arguments() -> None:
    with pytest.raises(ValueError, match="slots"):
        GatedClient(BlockingInner(), models.TASK_TWIN, slots=0)
