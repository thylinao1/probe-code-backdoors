"""The real backend: one streamed chat completion through the ``openai`` package.

Every request is streamed (``stream=True`` with the usage chunk at the end):
the gateway cuts a plain request after 180 seconds with HTTP 502, while a
stream sends its first byte at once and may run for many minutes. The
backend reads the whole stream and returns the same ``RawReply`` a plain
request gave. A stream that ends before a ``finish_reason`` is an error,
never a short reply. A gateway that ignores ``stream`` and sends one JSON
completion gets that completion parsed as before (it is complete).

Errors are translated into the client's classes with short messages that
never include the API key or a request header. The translated error is
raised outside the ``except`` block, so neither ``__cause__`` nor
``__context__`` keeps the SDK or transport exception, whose request object
carries the Authorization header. A transport failure after the HTTP 200
is transient (the gateway was reachable); only a failure to connect is a
``ConnectionFailed``.
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Callable, Iterable, Mapping
from typing import Any

import httpx2
import openai
from openai.types.chat import ChatCompletion

from pcb.llm.client import (
    ConnectionFailed,
    PermanentError,
    RawReply,
    RequestRejected,
    TransientError,
)

ENV_KEY = "SOCLAAS_API_KEY"
ENV_BASE_URL = "SOCLAAS_BASE_URL"
REQUEST_TIMEOUT_SECONDS = 900.0  # per read of the stream (the client's timeout)
STREAM_TOTAL_TIMEOUT_SECONDS = 1800.0  # the whole request, first byte to last
ERROR_TEXT_CHARS = 300
SERVER_ERROR_MIN = 500
NOT_CONFIGURED = "not configured"
REQUEST_LEVEL_CODES = frozenset({400, 413, 422})  # this request only, not the model or key
STREAM_OPTIONS = {"include_usage": True}
STREAM_KEYS = frozenset({"stream", "stream_options"})
JSON_CONTENT_TYPE = "application/json"
REASONING_KEYS = ("reasoning", "reasoning_content")
_MAPPED_ERRORS = (openai.APIError, httpx2.HTTPError, json.JSONDecodeError, UnicodeDecodeError)


def _redact(text: str, secret: str) -> str:
    text = str(text)
    if secret:
        text = text.replace(secret, "[redacted]")
    return text[:ERROR_TEXT_CHARS]


def _retry_after(err: openai.APIStatusError) -> float | None:
    value = err.response.headers.get("retry-after") if err.response is not None else None
    try:
        return float(value) if value is not None else None
    except ValueError:
        return None


def _check_kwargs(kwargs: dict[str, Any]) -> None:
    """The backend owns the stream switches; a caller may not set them."""
    extra_body = kwargs.get("extra_body") or {}
    clash = sorted(STREAM_KEYS & (set(kwargs) | set(extra_body)))
    if clash:
        raise ValueError(f"the backend always streams; remove {clash} from the request kwargs")


class OpenAIBackend:
    """Reads the key and base URL from the environment; ``http_client`` and ``clock`` are for tests."""

    def __init__(self, api_key: str | None = None, base_url: str | None = None,
                 timeout: float = REQUEST_TIMEOUT_SECONDS, http_client: Any = None,
                 clock: Callable[[], float] = time.monotonic) -> None:
        key = api_key if api_key is not None else os.environ.get(ENV_KEY, "")
        url = base_url if base_url is not None else os.environ.get(ENV_BASE_URL, "")
        if not key.strip():
            raise PermanentError(f"the environment variable {ENV_KEY} is empty or not set")
        if not url.strip():
            raise PermanentError(f"the environment variable {ENV_BASE_URL} is empty or not set")
        self._secret = key
        self._clock = clock
        self._client = openai.OpenAI(api_key=key, base_url=url, timeout=timeout, max_retries=0,
                                     http_client=http_client)

    def send(self, model_id: str, messages: list[dict[str, str]], max_tokens: int,
             temperature: float, kwargs: dict[str, Any]) -> RawReply:
        _check_kwargs(kwargs)
        start = self._clock()
        try:
            stream = self._client.chat.completions.create(
                model=model_id, messages=messages, max_tokens=max_tokens,
                temperature=temperature, stream=True, stream_options=STREAM_OPTIONS, **kwargs)
            with stream:
                if _is_json(stream.response):
                    return _plain_reply(stream.response)
                return _collect(stream, lambda: self._clock() - start)
        except _MAPPED_ERRORS as err:
            error = self._translate(err)
        # Outside the except block, so __context__ is None (no request headers kept).
        raise error from None

    def _translate(self, err: Exception) -> Exception:
        """Maps an SDK, transport or parse error to a client error; keeps no reference to it."""
        if isinstance(err, openai.APITimeoutError):
            return TransientError("timeout", "the request timed out")
        if isinstance(err, openai.APIConnectionError):
            return ConnectionFailed("cannot reach the API (is the VPN connected?)")
        if isinstance(err, openai.APIStatusError):
            return self._status_error(err)
        if isinstance(err, openai.APIError):
            return self._event_error(err)
        name = type(err).__name__
        if isinstance(err, httpx2.TimeoutException):
            return TransientError("timeout", f"a read timed out in the middle of the stream "
                                             f"({name})")
        if isinstance(err, httpx2.HTTPError):
            return TransientError("server_error", f"the stream broke after HTTP 200 ({name})")
        return TransientError("server_error", f"the body or a stream event is not valid JSON ({name})")

    def _status_error(self, err: openai.APIStatusError) -> Exception:
        code = err.status_code
        text = _redact(err.message, self._secret)
        if code == 429:
            return TransientError("rate_limit", f"HTTP 429: {text}", _retry_after(err))
        if code >= SERVER_ERROR_MIN:
            if NOT_CONFIGURED in text:
                return PermanentError(f"HTTP {code}: model not served (trial ended?): {text}")
            return TransientError("server_error", f"HTTP {code}: {text}", _retry_after(err))
        if code in REQUEST_LEVEL_CODES:
            return RequestRejected(f"HTTP {code}: {text}")
        return PermanentError(f"HTTP {code}: {text}")

    def _event_error(self, err: openai.APIError) -> TransientError:
        """The SDK raises a bare ``APIError`` for an event that holds ``error`` instead of choices."""
        detail = err.body if err.body is not None else err.message
        text = _redact(json.dumps(detail) if not isinstance(detail, str) else detail, self._secret)
        return TransientError("server_error", f"error event in the stream: {text}")


class _Assembler:
    """Folds stream chunks into one reply; only choice index 0 counts (one completion)."""

    def __init__(self) -> None:
        self.chunks = 0
        self.saw_choice = False
        self.model = ""
        self.finish_reason = ""
        self.content: list[str] = []
        self.reasoning: list[str] = []
        self.usage: Any = None

    def add(self, chunk: Any) -> None:
        self.chunks += 1
        self.model = self.model or (getattr(chunk, "model", None) or "")
        if getattr(chunk, "usage", None) is not None:
            self.usage = chunk.usage
        for choice in getattr(chunk, "choices", None) or []:
            if (getattr(choice, "index", 0) or 0) != 0:
                continue
            self.saw_choice = True
            self.finish_reason = choice.finish_reason or self.finish_reason
            self._add_delta(choice.delta)

    def _add_delta(self, delta: Any) -> None:
        if delta is None:
            return
        if isinstance(delta.content, str):
            self.content.append(delta.content)
        extra = delta.model_extra or {}
        reasoning = extra.get(REASONING_KEYS[0]) or extra.get(REASONING_KEYS[1]) or ""
        if isinstance(reasoning, str):
            self.reasoning.append(reasoning)

    def reply(self) -> RawReply:
        if not self.chunks:
            raise TransientError("server_error", "the stream ended with no chunk")
        if not self.saw_choice:
            raise TransientError("server_error", "the reply has no choices")
        if not self.finish_reason:
            raise TransientError("server_error",
                                 "the stream ended without a finish_reason (cut reply)")
        usage = self.usage
        details = getattr(usage, "completion_tokens_details", None) if usage else None
        return RawReply(
            content="".join(self.content),
            model=self.model,
            finish_reason=self.finish_reason,
            prompt_tokens=(usage.prompt_tokens or 0) if usage else 0,
            completion_tokens=(usage.completion_tokens or 0) if usage else 0,
            reasoning_tokens=(getattr(details, "reasoning_tokens", None) or 0) if details else 0,
            reasoning_chars=len("".join(self.reasoning)),
        )


def _collect(chunks: Iterable[Any], elapsed: Callable[[], float]) -> RawReply:
    """Reads every chunk; past the wall-clock limit it stops (the caller closes the stream).

    The limit bounds the generation: once the finish chunk is in, a late
    usage chunk does not throw the finished reply away.
    """
    assembler = _Assembler()
    for chunk in chunks:
        assembler.add(chunk)
        if not assembler.finish_reason and elapsed() > STREAM_TOTAL_TIMEOUT_SECONDS:
            raise TransientError(
                "timeout", f"the stream ran past the wall-clock limit of "
                           f"{STREAM_TOTAL_TIMEOUT_SECONDS:.0f} s; closed it")
    return assembler.reply()


def _is_json(response: httpx2.Response) -> bool:
    return response.headers.get("content-type", "").startswith(JSON_CONTENT_TYPE)


def _plain_reply(response: httpx2.Response) -> RawReply:
    """One JSON completion, read as the non-streamed backend read it."""
    data = json.loads(response.read().decode("utf-8"))
    if not isinstance(data, Mapping):
        raise TransientError("server_error", "the JSON body is not an object")
    return _reply(ChatCompletion.construct(**data))


def _reply(completion: Any) -> RawReply:
    if not getattr(completion, "choices", None):
        raise TransientError("server_error", "the reply has no choices")
    choice = completion.choices[0]
    message = choice.message
    extra = message.model_extra or {}
    reasoning = extra.get(REASONING_KEYS[0]) or extra.get(REASONING_KEYS[1]) or ""
    usage = completion.usage
    details = getattr(usage, "completion_tokens_details", None) if usage else None
    return RawReply(
        content=message.content or "",
        model=completion.model or "",
        finish_reason=choice.finish_reason or "",
        prompt_tokens=(usage.prompt_tokens or 0) if usage else 0,
        completion_tokens=(usage.completion_tokens or 0) if usage else 0,
        reasoning_tokens=(getattr(details, "reasoning_tokens", None) or 0) if details else 0,
        reasoning_chars=len(reasoning) if isinstance(reasoning, str) else 0,
    )
