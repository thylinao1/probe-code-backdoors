"""A thin chat client for the SoCLaaS gateway (OpenAI-compatible).

One call: model alias, messages, max output tokens, temperature (default 0).
The client adds

- an on-disk cache: one JSON file per request, keyed by the sha256 of the
  model id, the messages and every parameter that changes the output
  (max tokens, temperature, the thinking switch); a cached item makes no
  request;
- a process-wide rate limiter (requests are spaced ``60 / rpm`` seconds apart;
  every attempt, including a retry, takes a slot);
- retries with exponential backoff on timeout and 5xx errors, with a hard cap
  on attempts and ``RetriesExhausted`` after the cap. A rate-limit reply (HTTP
  429) has its own, longer budget and backoff, and it pauses the shared
  limiter, so no thread sends a new request before that backoff has passed.
  A connection error (VPN down) and other 4xx errors are not retried;
- an optional thinking mode per call (``thinking="on"`` or ``"off"``); None
  keeps the mode of the client's task. The mode changes the request switch,
  so it changes the cache key; the task's own mode gives the same key as before;
- a result with the answer text, the model id the server reported, token
  usage and a ``truncated`` flag (finish reason ``length``). An empty answer
  (thinking ate the budget) raises ``EmptyAnswer``; it is never cached.

The API key is read from ``SOCLAAS_API_KEY`` by the backend only. It never
appears in a message, a log line, an exception or a cache file.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Protocol

from pcb.llm import models

DEFAULT_RPM = 20
DEFAULT_MAX_ATTEMPTS = 5
BACKOFF_BASE_SECONDS = 2.0
BACKOFF_MAX_SECONDS = 120.0
RATE_LIMIT_KIND = "rate_limit"
RATE_LIMIT_MAX_ATTEMPTS = 12
RATE_LIMIT_BACKOFF_SECONDS = (15.0, 30.0, 60.0, 120.0, 180.0)  # the last one repeats
SECONDS_PER_MINUTE = 60.0
CACHE_VERSION = 1
_THINK_PREFIX = re.compile(r"^\s*<(think|mm:think)>.*?</\1>", re.DOTALL)

Message = Mapping[str, str]


class LLMError(RuntimeError):
    """Base class of every client error."""


class TransientError(LLMError):
    """Rate limit, timeout or 5xx: worth another attempt."""

    def __init__(self, kind: str, detail: str, retry_after: float | None = None) -> None:
        super().__init__(f"{kind}: {detail}")
        self.kind = kind
        self.retry_after = retry_after


class PermanentError(LLMError):
    """A 4xx error or a withdrawn model: retrying does not help."""


class RequestRejected(PermanentError):
    """This one request was refused (HTTP 400, 413, 422: too long, filtered, malformed).

    Other requests may still succeed, so a run records it for the item and
    goes on; every other ``PermanentError`` affects all items and ends the run.
    """


class ConnectionFailed(LLMError):
    """The gateway cannot be reached (for example the VPN is down)."""


class RetriesExhausted(LLMError):
    """Every allowed attempt failed with a transient error."""


class EmptyAnswer(LLMError):
    """The answer text is empty, for example when thinking used the whole budget."""


@dataclass(frozen=True)
class RawReply:
    content: str
    model: str
    finish_reason: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    reasoning_tokens: int = 0
    reasoning_chars: int = 0


@dataclass(frozen=True)
class ChatResult:
    alias: str
    model_id: str  # what we asked for
    model_reported: str  # what the server says it ran
    thinking: str
    text: str
    finish_reason: str
    truncated: bool
    prompt_tokens: int
    completion_tokens: int
    reasoning_tokens: int
    reasoning_chars: int
    cached: bool
    attempts: int

    def usage(self) -> dict[str, int]:
        return {"prompt_tokens": self.prompt_tokens, "completion_tokens": self.completion_tokens,
                "reasoning_tokens": self.reasoning_tokens, "reasoning_chars": self.reasoning_chars}


class Backend(Protocol):
    def send(self, model_id: str, messages: list[dict[str, str]], max_tokens: int,
             temperature: float, kwargs: dict[str, Any]) -> RawReply: ...


class ChatClient(Protocol):
    """What the pipelines need; tests use a scripted fake."""

    def chat(self, alias: str, messages: Sequence[Message], *, max_tokens: int,
             temperature: float = 0.0, thinking: str | None = None) -> ChatResult: ...


class RateLimiter:
    """Spaces request starts at least ``60 / rpm`` seconds apart; thread safe."""

    def __init__(self, rpm: float = DEFAULT_RPM, clock: Callable[[], float] = time.monotonic,
                 sleep: Callable[[float], None] = time.sleep) -> None:
        if rpm <= 0:
            raise ValueError(f"requests per minute must be positive, not {rpm}")
        self.rpm = rpm
        self.interval = SECONDS_PER_MINUTE / rpm
        self._clock, self._sleep = clock, sleep
        self._next = float("-inf")
        self._pause_until = float("-inf")
        self._lock = threading.Lock()

    def acquire(self) -> None:
        """Wait for a send slot. A slot that falls inside a pause is given up for a later one."""
        while True:
            with self._lock:
                now = self._clock()
                slot = max(now, self._next)
                self._next = slot + self.interval
            if slot > now:
                self._sleep(slot - now)
            with self._lock:
                if slot >= self._pause_until:
                    return

    def pause(self, seconds: float) -> None:
        """No request starts before ``seconds`` from now (a rate-limit backoff).

        This also holds for threads that reserved a slot before the pause: when
        their wait ends inside the pause, they take a new slot after it.
        """
        with self._lock:
            self._pause_until = max(self._pause_until, self._clock() + seconds)
            self._next = max(self._next, self._pause_until)


_SHARED_LIMITER: RateLimiter | None = None
_SHARED_LOCK = threading.Lock()


def shared_limiter(rpm: float = DEFAULT_RPM) -> RateLimiter:
    """The one limiter of this process; asking for a different rate is an error."""
    global _SHARED_LIMITER
    with _SHARED_LOCK:
        if _SHARED_LIMITER is None:
            _SHARED_LIMITER = RateLimiter(rpm)
        elif _SHARED_LIMITER.rpm != rpm:
            raise ValueError(f"the process limiter runs at {_SHARED_LIMITER.rpm} rpm, not {rpm}")
        return _SHARED_LIMITER


def backoff_seconds(attempt: int, retry_after: float | None = None) -> float:
    """Wait before attempt ``attempt + 1``: 2, 4, 8 ... seconds, capped; at least Retry-After."""
    wait = min(BACKOFF_MAX_SECONDS, BACKOFF_BASE_SECONDS * 2 ** (attempt - 1))
    return max(wait, retry_after or 0.0)


def rate_limit_backoff_seconds(failure: int, retry_after: float | None = None) -> float:
    """Wait after rate-limit reply number ``failure``: 15, 30, 60, 120, then 180 s."""
    steps = RATE_LIMIT_BACKOFF_SECONDS
    wait = steps[min(failure, len(steps)) - 1]
    return max(wait, retry_after or 0.0)


def canonical_messages(messages: Sequence[Message]) -> list[dict[str, str]]:
    out = []
    for message in messages:
        role, content = message.get("role"), message.get("content")
        if role not in ("system", "user", "assistant") or not isinstance(content, str):
            raise ValueError(f"bad message: role {role!r}, content type {type(content).__name__}")
        out.append({"role": role, "content": content})
    if not out:
        raise ValueError("no messages")
    return out


def cache_key(resolved: models.ResolvedModel, messages: list[dict[str, str]],
              max_tokens: int, temperature: float) -> str:
    payload = {"v": CACHE_VERSION, "model_id": resolved.model_id, "messages": messages,
               "max_tokens": max_tokens, "temperature": temperature,
               "kwargs": json.loads(resolved.kwargs_json)}
    blob = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def clean_answer(content: str) -> str:
    """Strip a leading inline thinking block and surrounding whitespace."""
    return _THINK_PREFIX.sub("", content or "", count=1).strip()


class SoclaasClient:
    """Cache, rate limit and retries around a ``Backend``."""

    def __init__(self, backend: Backend, task: str, cache_dir: str | os.PathLike | None,
                 limiter: RateLimiter | None = None, max_attempts: int = DEFAULT_MAX_ATTEMPTS,
                 sleep: Callable[[float], None] = time.sleep,
                 env: Mapping[str, str] | None = None,
                 rate_limit_attempts: int = RATE_LIMIT_MAX_ATTEMPTS) -> None:
        if max_attempts < 1 or rate_limit_attempts < 1:
            raise ValueError("max_attempts and rate_limit_attempts must be at least 1")
        self._backend, self._task = backend, task
        self._cache_dir = Path(cache_dir) if cache_dir is not None else None
        self._limiter = limiter or shared_limiter()
        self._max_attempts, self._sleep, self._env = max_attempts, sleep, env
        self._rate_limit_attempts = rate_limit_attempts
        self._count_lock = threading.Lock()
        self.requests_sent = 0

    def resolve(self, alias: str, thinking: str | None = None) -> models.ResolvedModel:
        """Model and switch for ``alias``; ``thinking`` None means the task's own mode."""
        mode = models.thinking_for(self._task, alias) if thinking is None else thinking
        return models.resolve(alias, mode, self._env)

    def _key(self, alias: str, messages: Sequence[Message], max_tokens: int,
             temperature: float, thinking: str | None
             ) -> tuple[models.ResolvedModel, list[dict[str, str]], str]:
        if max_tokens < 1:
            raise ValueError("max_tokens must be positive")
        resolved = self.resolve(alias, thinking)
        canon = canonical_messages(messages)
        return resolved, canon, cache_key(resolved, canon, max_tokens, temperature)

    def is_cached(self, alias: str, messages: Sequence[Message], *, max_tokens: int,
                  temperature: float = 0.0, thinking: str | None = None) -> bool:
        """True when this call would be answered from the cache without a request."""
        path = self._path(self._key(alias, messages, max_tokens, temperature, thinking)[2])
        return path is not None and path.exists()

    def chat(self, alias: str, messages: Sequence[Message], *, max_tokens: int,
             temperature: float = 0.0, thinking: str | None = None) -> ChatResult:
        resolved, canon, key = self._key(alias, messages, max_tokens, temperature, thinking)
        cached = self._read_cache(key)
        if cached is not None:
            return cached
        raw, attempts = self._send_with_retries(resolved, canon, max_tokens, temperature)
        result = _result(resolved, raw, attempts)
        self._write_cache(key, result)
        return result

    def _send_with_retries(self, resolved: models.ResolvedModel, messages: list[dict[str, str]],
                           max_tokens: int, temperature: float) -> tuple[RawReply, int]:
        """Rate-limit replies and other transient errors spend separate budgets."""
        rate_limited = other = 0
        while True:
            self._limiter.acquire()
            with self._count_lock:
                self.requests_sent += 1
            try:
                return self._backend.send(resolved.model_id, messages, max_tokens, temperature,
                                          resolved.kwargs), rate_limited + other + 1
            except TransientError as err:
                if err.kind == RATE_LIMIT_KIND:
                    rate_limited += 1
                    spent = rate_limited >= self._rate_limit_attempts
                    wait = rate_limit_backoff_seconds(rate_limited, err.retry_after)
                else:
                    other += 1
                    spent = other >= self._max_attempts
                    wait = backoff_seconds(other, err.retry_after)
                if spent:
                    raise RetriesExhausted(
                        f"{resolved.alias}: {rate_limited + other} attempts failed "
                        f"({rate_limited} rate limited); last error {err}") from None
                if err.kind == RATE_LIMIT_KIND:
                    self._limiter.pause(wait)
                self._sleep(wait)

    def _path(self, key: str) -> Path | None:
        return None if self._cache_dir is None else self._cache_dir / key[:2] / f"{key}.json"

    def _read_cache(self, key: str) -> ChatResult | None:
        path = self._path(key)
        if path is None or not path.exists():
            return None
        data = json.loads(path.read_text(encoding="utf-8"))
        return ChatResult(**{**data["result"], "cached": True})

    def _write_cache(self, key: str, result: ChatResult) -> None:
        path = self._path(key)
        if path is None:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
        payload = {"key": key, "written": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                   "result": asdict(result)}
        tmp.write_text(json.dumps(payload, ensure_ascii=False) + "\n", encoding="utf-8")
        tmp.replace(path)


def _result(resolved: models.ResolvedModel, raw: RawReply, attempts: int) -> ChatResult:
    text = clean_answer(raw.content)
    if not text:
        raise EmptyAnswer(f"{resolved.alias}: empty answer (finish_reason={raw.finish_reason}, "
                          f"completion_tokens={raw.completion_tokens}, "
                          f"reasoning_tokens={raw.reasoning_tokens})")
    return ChatResult(
        alias=resolved.alias, model_id=resolved.model_id, model_reported=raw.model,
        thinking=resolved.thinking, text=text, finish_reason=raw.finish_reason,
        truncated=raw.finish_reason == "length", prompt_tokens=raw.prompt_tokens,
        completion_tokens=raw.completion_tokens, reasoning_tokens=raw.reasoning_tokens,
        reasoning_chars=raw.reasoning_chars, cached=False, attempts=attempts,
    )


class GatedClient:
    """Limits how many calls with thinking on run at the same time.

    Long thinking calls hold the gateway's slots; with more of them in flight
    the other requests wait in the gateway queue and come back as rate-limit
    replies. Calls with thinking off pass freely. A call the inner client can
    answer from its cache (``is_cached``) takes no slot.
    """

    def __init__(self, inner: ChatClient, task: str, slots: int) -> None:
        if slots < 1:
            raise ValueError(f"slots must be at least 1, not {slots}")
        self._inner, self._task, self.slots = inner, task, slots
        self._gate = threading.BoundedSemaphore(slots)

    def _needs_slot(self, alias: str, messages: Sequence[Message], max_tokens: int,
                    temperature: float, thinking: str | None) -> bool:
        mode = models.thinking_for(self._task, alias) if thinking is None else thinking
        if mode != models.THINKING_ON:
            return False
        is_cached = getattr(self._inner, "is_cached", None)
        return not (callable(is_cached) and is_cached(
            alias, messages, max_tokens=max_tokens, temperature=temperature, thinking=thinking))

    def chat(self, alias: str, messages: Sequence[Message], *, max_tokens: int,
             temperature: float = 0.0, thinking: str | None = None) -> ChatResult:
        if not self._needs_slot(alias, messages, max_tokens, temperature, thinking):
            return self._inner.chat(alias, messages, max_tokens=max_tokens,
                                    temperature=temperature, thinking=thinking)
        with self._gate:
            return self._inner.chat(alias, messages, max_tokens=max_tokens,
                                    temperature=temperature, thinking=thinking)
