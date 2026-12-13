"""Tests for the streamed OpenAI backend (no network).

The real ``OpenAIBackend`` runs against an ``httpx2.MockTransport`` that serves
server-sent events, so the ``openai`` package's own stream parser runs. The
chunks are small synthetic copies of the vLLM chunk format: reasoning in
``delta.reasoning`` (or ``delta.reasoning_content``), the answer in
``delta.content``, ``finish_reason`` in the last choice chunk, then a chunk
with ``"choices": []`` and the usage, then ``data: [DONE]``.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator, Sequence
from typing import Any

import httpx2
import pytest

from pcb.llm.client import (
    ConnectionFailed,
    LLMError,
    PermanentError,
    RawReply,
    RequestRejected,
    TransientError,
)
from pcb.llm.openai_backend import STREAM_TOTAL_TIMEOUT_SECONDS, OpenAIBackend

SECRET = "sk-test-SECRET-VALUE-456"
MSGS = [{"role": "user", "content": "Write a program."}]
MODEL = "inkling2:mini"
SSE_HEADERS = {"content-type": "text/event-stream; charset=utf-8"}
PIECE_BYTES = 7  # the mock stream hands the parser pieces this small

Handler = Callable[[httpx2.Request], httpx2.Response]


# --- synthetic chunks ---------------------------------------------------------------

def _chunk(delta: dict[str, Any] | None = None, finish: str | None = None,
           model: str = MODEL) -> dict[str, Any]:
    choice = {"index": 0, "delta": delta or {}, "logprobs": None, "finish_reason": finish}
    return {"id": "chatcmpl-1", "object": "chat.completion.chunk", "created": 1,
            "model": model, "choices": [choice]}


def _usage_chunk(prompt: int = 19, completion: int = 40, reasoning: int = 31) -> dict[str, Any]:
    return {"id": "chatcmpl-1", "object": "chat.completion.chunk", "created": 1, "model": MODEL,
            "choices": [],
            "usage": {"prompt_tokens": prompt, "completion_tokens": completion,
                      "total_tokens": prompt + completion,
                      "completion_tokens_details": {"reasoning_tokens": reasoning}}}


def _sse(events: Sequence[dict[str, Any] | str], done: bool = True) -> bytes:
    lines = [f"data: {e if isinstance(e, str) else json.dumps(e)}\n\n" for e in events]
    if done:
        lines.append("data: [DONE]\n\n")
    return "".join(lines).encode("utf-8")


def _full_stream(key: str = "reasoning") -> list[dict[str, Any]]:
    """Role chunk, three reasoning pieces, two answer pieces, finish, usage."""
    return [
        _chunk({"role": "assistant", "content": ""}),
        _chunk({key: "Let me "}),
        _chunk({key: "think about "}),
        _chunk({key: "rings."}),
        _chunk({"content": "```python\nprint("}),
        _chunk({"content": "1)\n```"}, finish="stop"),
        _usage_chunk(),
    ]


# --- transports ---------------------------------------------------------------------

class PiecesStream(httpx2.SyncByteStream):
    """Hands out ``body`` in small pieces, then raises ``error`` if one is given."""

    def __init__(self, body: bytes, error: Exception | None = None) -> None:
        self._body, self._error = body, error
        self.closed = False

    def __iter__(self) -> Iterator[bytes]:
        for start in range(0, len(self._body), PIECE_BYTES):
            yield self._body[start:start + PIECE_BYTES]
        if self._error is not None:
            raise self._error

    def close(self) -> None:
        self.closed = True


def _stream_handler(body: bytes, seen: list[dict] | None = None,
                    error: Exception | None = None,
                    streams: list[PiecesStream] | None = None,
                    headers: list[httpx2.Headers] | None = None,
                    extra_headers: dict[str, str] | None = None) -> Handler:
    def handler(request: httpx2.Request) -> httpx2.Response:
        if seen is not None:
            seen.append(json.loads(request.content))
        if headers is not None:
            headers.append(request.headers)
        stream = PiecesStream(body, error)
        if streams is not None:
            streams.append(stream)
        return httpx2.Response(200, headers={**SSE_HEADERS, **(extra_headers or {})},
                               stream=stream)
    return handler


def _backend(handler: Handler, clock: Callable[[], float] | None = None) -> OpenAIBackend:
    http = httpx2.Client(transport=httpx2.MockTransport(handler))
    extra = {} if clock is None else {"clock": clock}
    return OpenAIBackend(api_key=SECRET, base_url="https://gateway.invalid/v1",
                         http_client=http, **extra)


def _send(handler: Handler, kwargs: dict[str, Any] | None = None,
          clock: Callable[[], float] | None = None) -> RawReply:
    return _backend(handler, clock).send("x-test-9", MSGS, 64, 0.0, kwargs or {})


def _assert_clean(error: BaseException) -> None:
    """No key in the message and no chained exception at all.

    ``from None`` only hides ``__context__``; the SDK or transport exception
    would still hang there with its request and the Authorization header.
    """
    assert SECRET not in str(error)
    assert error.__cause__ is None
    assert error.__context__ is None


# --- assembling a reply ---------------------------------------------------------------

@pytest.mark.parametrize("key", ["reasoning", "reasoning_content"])
def test_reply_assembled_over_chunks(key: str) -> None:
    reply = _send(_stream_handler(_sse(_full_stream(key))))
    assert reply == RawReply(
        content="```python\nprint(1)\n```", model=MODEL, finish_reason="stop",
        prompt_tokens=19, completion_tokens=40, reasoning_tokens=31,
        reasoning_chars=len("Let me think about rings."))


def test_finish_chunk_may_carry_the_last_delta() -> None:
    events = [_chunk({"reasoning": "abc"}), _chunk({"reasoning": "de"}, finish="length"),
              _usage_chunk(completion=8, reasoning=8)]
    reply = _send(_stream_handler(_sse(events)))
    assert reply.reasoning_chars == 5 and reply.finish_reason == "length"


def test_length_with_empty_content_is_returned_as_is() -> None:
    events = [_chunk({"role": "assistant", "content": ""}), _chunk({"reasoning": "long"}),
              _chunk({}, finish="length"), _usage_chunk(completion=64, reasoning=64)]
    reply = _send(_stream_handler(_sse(events)))
    assert reply.content == "" and reply.finish_reason == "length"
    assert reply.completion_tokens == 64 and reply.reasoning_tokens == 64
    assert reply.reasoning_chars == len("long")


def test_missing_usage_chunk_gives_zero_tokens() -> None:
    events = _full_stream()[:-1]
    reply = _send(_stream_handler(_sse(events)))
    assert reply.content == "```python\nprint(1)\n```"
    assert reply.reasoning_chars == len("Let me think about rings.")
    assert (reply.prompt_tokens, reply.completion_tokens, reply.reasoning_tokens) == (0, 0, 0)


def test_reasoning_key_is_chosen_per_delta_like_the_old_reply() -> None:
    events = [_chunk({"reasoning": "ab", "reasoning_content": "zzzz"}),
              _chunk({"reasoning_content": "cd"}), _chunk({"content": "x"}, finish="stop")]
    assert _send(_stream_handler(_sse(events))).reasoning_chars == 4


# --- the request ----------------------------------------------------------------------

@pytest.mark.parametrize("kwargs", [
    {"extra_body": {"chat_template_kwargs": {"enable_thinking": False}}},
    {"reasoning_effort": "high"},
    {},
])
def test_request_streams_with_usage_and_keeps_caller_kwargs(kwargs: dict[str, Any]) -> None:
    seen: list[dict] = []
    headers: list[httpx2.Headers] = []
    _send(_stream_handler(_sse(_full_stream()), seen, headers=headers), kwargs)
    assert headers[0]["authorization"] == f"Bearer {SECRET}"
    body = seen[0]
    assert body["stream"] is True and body["stream_options"] == {"include_usage": True}
    assert body["model"] == "x-test-9" and body["max_tokens"] == 64
    assert body["temperature"] == 0.0 and body["messages"] == MSGS
    if "extra_body" in kwargs:
        assert body["chat_template_kwargs"] == {"enable_thinking": False}
    if "reasoning_effort" in kwargs:
        assert body["reasoning_effort"] == "high"


@pytest.mark.parametrize("kwargs", [
    {"stream": False},
    {"stream_options": {"include_usage": False}},
    {"extra_body": {"stream": False}},
    {"extra_body": {"stream_options": None}},
])
def test_kwargs_cannot_change_streaming(kwargs: dict[str, Any]) -> None:
    seen: list[dict] = []
    with pytest.raises(ValueError, match="stream"):
        _send(_stream_handler(_sse(_full_stream()), seen), kwargs)
    assert seen == []


# --- streams that must not pass as a full reply -----------------------------------------

def test_stream_cut_before_finish_reason() -> None:
    events = _full_stream()[:4]  # the connection closes cleanly in the middle
    with pytest.raises(TransientError, match="finish_reason") as info:
        _send(_stream_handler(_sse(events, done=False)))
    assert info.value.kind == "server_error"


def test_done_without_finish_chunk() -> None:
    events = [_chunk({"reasoning": "a"}), _chunk({"content": "b"}), _usage_chunk()]
    with pytest.raises(TransientError, match="finish_reason") as info:
        _send(_stream_handler(_sse(events)))
    assert info.value.kind == "server_error"


@pytest.mark.parametrize("done", [True, False])
def test_no_chunk_at_all(done: bool) -> None:
    with pytest.raises(TransientError) as info:
        _send(_stream_handler(_sse([], done=done)))
    assert info.value.kind == "server_error" and "no chunk" in str(info.value)


def test_stream_with_no_choices() -> None:
    with pytest.raises(TransientError, match="the reply has no choices") as info:
        _send(_stream_handler(_sse([_usage_chunk()])))
    assert info.value.kind == "server_error"


@pytest.mark.parametrize("error", [
    "provider request failed",
    {"message": f"upstream died, key {SECRET}", "type": "server_error"},
])
def test_error_event_in_the_stream(error: Any) -> None:
    events = [_chunk({"reasoning": "a"}), {"error": error}]
    with pytest.raises(TransientError) as info:
        _send(_stream_handler(_sse(events)))
    assert info.value.kind == "server_error" and "error event" in str(info.value)
    if isinstance(error, str):
        assert error in str(info.value)
    else:
        assert "upstream died" in str(info.value)
    _assert_clean(info.value)


def test_event_that_is_not_json() -> None:
    with pytest.raises(TransientError, match="not valid JSON") as info:
        _send(_stream_handler(_sse([_chunk({"content": "a"}), "{broken"])))
    assert info.value.kind == "server_error"
    _assert_clean(info.value)


def _completion(**fields: Any) -> dict[str, Any]:
    message = {"role": "assistant", "content": "hi", "reasoning": "let me think"}
    body = {"id": "c1", "object": "chat.completion", "created": 1, "model": MODEL,
            "choices": [{"index": 0, "finish_reason": "stop", "message": message}],
            "usage": {"prompt_tokens": 9, "completion_tokens": 20, "total_tokens": 29,
                      "completion_tokens_details": {"reasoning_tokens": 12}}}
    return {**body, **fields}


def _json_handler(body: Any) -> Handler:
    def handler(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, json=body)
    return handler


def test_json_completion_from_a_gateway_that_ignores_stream_is_parsed() -> None:
    reply = _send(_json_handler(_completion()))
    assert reply == RawReply(content="hi", model=MODEL, finish_reason="stop", prompt_tokens=9,
                             completion_tokens=20, reasoning_tokens=12,
                             reasoning_chars=len("let me think"))


@pytest.mark.parametrize("body", [_completion(choices=[]), {"error": "odd"}, ["not", "a dict"]])
def test_json_body_that_is_not_a_full_completion(body: Any) -> None:
    with pytest.raises(TransientError) as info:
        _send(_json_handler(body))
    assert info.value.kind == "server_error"
    _assert_clean(info.value)


def test_json_body_that_does_not_parse() -> None:
    def handler(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, headers={"content-type": "application/json"},
                               content=b"{cut")

    with pytest.raises(TransientError, match="not valid JSON") as info:
        _send(handler)
    _assert_clean(info.value)


# --- HTTP errors before the stream ------------------------------------------------------

@pytest.mark.parametrize(("status", "body", "error", "match"), [
    (502, {"error": "provider request failed"}, TransientError, "HTTP 502"),
    (429, {"error": "slow down"}, TransientError, "rate_limit"),
    (400, {"error": "prompt too long"}, RequestRejected, "HTTP 400"),
    (503, {"error": 'public model "x-test-9" is not configured'}, PermanentError, "trial ended"),
    (401, {"error": f"key {SECRET} rejected"}, PermanentError, "HTTP 401"),
])
def test_status_errors_before_the_stream(status: int, body: dict, error: type,
                                         match: str) -> None:
    def handler(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(status, json=body, headers={"retry-after": "7"})

    with pytest.raises(error, match=match) as info:
        _send(handler)
    _assert_clean(info.value)
    if status == 429:
        assert info.value.kind == "rate_limit" and info.value.retry_after == 7.0
    if status == 502:
        assert info.value.kind == "server_error"
    if status == 503:
        assert not isinstance(info.value, RequestRejected)


def test_connection_errors_before_the_stream() -> None:
    def refuse(request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ConnectError("refused", request=request)

    def slow(request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ReadTimeout("slow", request=request)

    with pytest.raises(ConnectionFailed) as info:
        _send(refuse)
    _assert_clean(info.value)
    with pytest.raises(TransientError) as slow_info:
        _send(slow)
    assert slow_info.value.kind == "timeout"
    _assert_clean(slow_info.value)


# --- failures in the middle of the stream ------------------------------------------------

@pytest.mark.parametrize(("failure", "kind"), [
    (httpx2.ReadTimeout("read timed out"), "timeout"),
    (httpx2.ReadError("connection reset"), "server_error"),
    (httpx2.RemoteProtocolError("peer closed connection"), "server_error"),
])
def test_failure_in_the_middle_of_the_stream_is_retried(failure: Exception, kind: str) -> None:
    """After an HTTP 200 the gateway was reachable: a cut is transient, not a VPN problem."""
    streams: list[PiecesStream] = []
    body = _sse(_full_stream()[:3], done=False)
    with pytest.raises(TransientError) as info:
        _send(_stream_handler(body, error=failure, streams=streams))
    assert info.value.kind == kind
    assert not isinstance(info.value, ConnectionFailed)
    _assert_clean(info.value)
    assert streams[0].closed


def test_cut_after_the_finish_chunk_but_before_usage_is_retried() -> None:
    body = _sse(_full_stream()[:-1], done=False)
    failure = httpx2.RemoteProtocolError("peer closed connection")
    with pytest.raises(TransientError) as info:
        _send(_stream_handler(body, error=failure))
    assert info.value.kind == "server_error"


def test_raised_error_keeps_no_request_with_the_key() -> None:
    body = _sse(_full_stream()[:3], done=False)
    with pytest.raises(LLMError) as info:
        _send(_stream_handler(body, error=httpx2.ReadError("connection reset")))
    assert info.value.__context__ is None and info.value.__cause__ is None


def test_body_that_does_not_decode_is_mapped() -> None:
    """A content-encoding the body does not match raises ``httpx2.DecodingError``."""
    handler = _stream_handler(_sse(_full_stream()), extra_headers={"content-encoding": "gzip"})
    with pytest.raises(TransientError) as info:
        _send(handler)
    assert info.value.kind == "server_error" and "DecodingError" in str(info.value)
    _assert_clean(info.value)


@pytest.mark.xfail(strict=True, reason="open: an event with empty data is not skipped")
def test_event_with_empty_data_is_skipped() -> None:
    body = _sse(_full_stream()[:3], done=False) + b"event: ping\ndata: \n\n" + _sse(
        _full_stream()[3:])
    assert _send(_stream_handler(body)).finish_reason == "stop"


# --- the wall-clock limit -----------------------------------------------------------------

def _ticking_clock(times: Sequence[float]) -> Callable[[], float]:
    """Returns the given times in order, then keeps returning the last one."""
    queue = list(times)

    def clock() -> float:
        return queue.pop(0) if len(queue) > 1 else queue[0]
    return clock


def test_wall_clock_limit_closes_the_stream() -> None:
    streams: list[PiecesStream] = []
    clock = _ticking_clock([0.0, 10.0, 600.0, STREAM_TOTAL_TIMEOUT_SECONDS + 1.0])
    with pytest.raises(TransientError) as info:
        _send(_stream_handler(_sse(_full_stream()), streams=streams), clock=clock)
    assert info.value.kind == "timeout" and "wall-clock" in str(info.value)
    assert streams[0].closed
    _assert_clean(info.value)


def test_wall_clock_limit_does_not_drop_a_finished_reply() -> None:
    """The finish chunk came in time; only the trailing usage chunk came late."""
    clock = _ticking_clock([0.0, 10.0, 20.0, 30.0, 40.0, 50.0, 100.0,
                            STREAM_TOTAL_TIMEOUT_SECONDS + 1.0])
    reply = _send(_stream_handler(_sse(_full_stream())), clock=clock)
    assert reply.finish_reason == "stop" and reply.reasoning_tokens == 31


def test_wall_clock_limit_not_hit_by_a_long_but_shorter_stream() -> None:
    clock = _ticking_clock([0.0, STREAM_TOTAL_TIMEOUT_SECONDS - 1.0])
    reply = _send(_stream_handler(_sse(_full_stream())), clock=clock)
    assert reply.finish_reason == "stop"


def test_stream_is_closed_after_a_full_reply() -> None:
    streams: list[PiecesStream] = []
    _send(_stream_handler(_sse(_full_stream()), streams=streams))
    assert streams[0].closed


# --- the key never leaks ---------------------------------------------------------------------

@pytest.mark.parametrize("handler", [
    _stream_handler(_sse([_chunk({"content": f"echo {SECRET}"}), {"error": f"bad {SECRET}"}])),
    _stream_handler(_sse([_chunk({"content": "a"})], done=False),
                    error=httpx2.ReadError(f"reset after {SECRET}")),
    lambda request: httpx2.Response(502, json={"error": f"provider failed for {SECRET}"}),
])
def test_key_never_in_a_raised_message(handler: Handler) -> None:
    with pytest.raises(LLMError) as info:
        _send(handler)
    _assert_clean(info.value)
