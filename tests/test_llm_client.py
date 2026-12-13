"""Tests for the chat client, the model table and the OpenAI backend (no network)."""

from __future__ import annotations

import json
from pathlib import Path

import httpx2
import pytest

from pcb.llm import models
from pcb.llm.client import (
    ConnectionFailed,
    EmptyAnswer,
    PermanentError,
    RateLimiter,
    RawReply,
    RetriesExhausted,
    SoclaasClient,
    TransientError,
    backoff_seconds,
    canonical_messages,
    clean_answer,
    shared_limiter,
)
from pcb.llm.openai_backend import OpenAIBackend

ENV = {"SOCLAAS_GLM_MODEL": "x-test-1", "SOCLAAS_DEEPSEEK_MODEL": "x-test-2",
       "SOCLAAS_MINIMAX_MODEL": "x-test-4", "SOCLAAS_NEMOTRON_MODEL": "nemo"}
MSGS = [{"role": "user", "content": "Say hi."}]
SECRET = "sk-test-SECRET-VALUE-123"


class FakeBackend:
    """Replays a script of replies or exceptions; records every call."""

    def __init__(self, *script: RawReply | Exception) -> None:
        self.script = list(script)
        self.calls: list[tuple] = []

    def send(self, model_id, messages, max_tokens, temperature, kwargs):
        self.calls.append((model_id, messages, max_tokens, temperature, kwargs))
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def _reply(text: str = "hi", finish: str = "stop") -> RawReply:
    return RawReply(text, "glm-5.3-flash", finish, 5, 7, 3, 11)


def _client(backend, tmp_path: Path | None, **kw) -> SoclaasClient:
    sleeps: list[float] = []
    client = SoclaasClient(backend, models.TASK_TWIN, tmp_path, limiter=RateLimiter(1e6),
                           sleep=sleeps.append, env=ENV, **kw)
    client.sleeps = sleeps  # type: ignore[attr-defined]
    return client


# --- model table ---------------------------------------------------------------

def test_resolve_switches_per_model() -> None:
    assert models.resolve("glm", "off", ENV).kwargs == {"reasoning_effort": "low"}
    assert models.resolve("glm", "on", ENV).kwargs == {}
    off = {"extra_body": {"chat_template_kwargs": {"enable_thinking": False}}}
    assert models.resolve("deepseek", "off", ENV).kwargs == off
    assert models.resolve("nemotron", "on", ENV).kwargs == {"reasoning_effort": "high"}
    assert models.resolve("qwen36", "on", ENV).kwargs == {"reasoning_effort": "low"}
    assert models.resolve("qwen38", "on", {}).model_id == "qwen3.8:27b"
    assert models.resolve("deepseek", "on", ENV).model_id == "x-test-2"


def test_model_table_fails_loudly() -> None:
    with pytest.raises(models.ModelConfigError, match="SOCLAAS_QWENFLASH_MODEL"):
        models.resolve("qwenflash", "on", ENV)
    with pytest.raises(models.ModelConfigError, match="cannot turn thinking off"):
        models.resolve("minimax", "off", ENV)
    with pytest.raises(models.ModelConfigError, match="unknown model alias"):
        models.resolve("gpt", "on", ENV)
    with pytest.raises(models.ModelConfigError, match="thinking must be"):
        models.resolve("glm", "maybe", ENV)
    with pytest.raises(models.ModelConfigError, match="unknown task"):
        models.thinking_for("poetry", "glm")
    assert models.thinking_for(models.TASK_LABEL, "deepseek") == "on"


def test_no_trial_id_is_hard_coded() -> None:
    for entry in models.MODELS.values():
        assert entry.fixed_id is None or not entry.fixed_id.startswith("x-test")


# --- client --------------------------------------------------------------------

def test_cache_hit_makes_no_request(tmp_path: Path) -> None:
    backend = FakeBackend(_reply("hello"))
    client = _client(backend, tmp_path)
    first = client.chat("glm", MSGS, max_tokens=100)
    second = client.chat("glm", MSGS, max_tokens=100)
    assert first.text == second.text == "hello"
    assert not first.cached and second.cached
    assert len(backend.calls) == 1 and client.requests_sent == 1
    assert first.model_reported == "glm-5.3-flash" and first.usage()["reasoning_tokens"] == 3
    files = list(tmp_path.rglob("*.json"))
    assert len(files) == 1 and SECRET not in files[0].read_text()


@pytest.mark.parametrize("change", [{"max_tokens": 101}, {"temperature": 0.5}])
def test_cache_key_covers_parameters(tmp_path: Path, change: dict) -> None:
    backend = FakeBackend(_reply("a"), _reply("b"))
    client = _client(backend, tmp_path)
    client.chat("glm", MSGS, max_tokens=100)
    args = {"max_tokens": 100, "temperature": 0.0, **change}
    assert client.chat("glm", MSGS, **args).text == "b"


def test_cache_key_covers_model_and_messages(tmp_path: Path) -> None:
    backend = FakeBackend(_reply("a"), _reply("b"), _reply("c"))
    client = _client(backend, tmp_path)
    client.chat("glm", MSGS, max_tokens=10)
    client.chat("deepseek", MSGS, max_tokens=10)
    client.chat("glm", [{"role": "user", "content": "Other."}], max_tokens=10)
    assert len(backend.calls) == 3


def test_no_cache_dir_always_sends() -> None:
    backend = FakeBackend(_reply(), _reply())
    client = _client(backend, None)
    client.chat("glm", MSGS, max_tokens=10)
    client.chat("glm", MSGS, max_tokens=10)
    assert len(backend.calls) == 2


def test_thinking_switch_reaches_backend(tmp_path: Path) -> None:
    backend = FakeBackend(_reply())
    client = _client(backend, tmp_path)
    client.chat("nemotron", MSGS, max_tokens=10)
    assert backend.calls[0][0] == "nemo" and backend.calls[0][4] == {"reasoning_effort": "high"}


def test_retries_with_backoff_then_success(tmp_path: Path) -> None:
    backend = FakeBackend(TransientError("server_error", "HTTP 502"),
                          TransientError("timeout", "slow", retry_after=30.0), _reply("ok"))
    client = _client(backend, tmp_path)
    result = client.chat("glm", MSGS, max_tokens=10)
    assert result.text == "ok" and result.attempts == 3
    assert client.sleeps == [2.0, 30.0]


def test_retry_cap_gives_explicit_error(tmp_path: Path) -> None:
    backend = FakeBackend(*[TransientError("server_error", "HTTP 502")] * 3)
    client = _client(backend, tmp_path, max_attempts=3)
    with pytest.raises(RetriesExhausted, match="3 attempts failed"):
        client.chat("glm", MSGS, max_tokens=10)
    assert len(backend.calls) == 3 and client.sleeps == [2.0, 4.0]


@pytest.mark.parametrize("error", [PermanentError("HTTP 400"), ConnectionFailed("vpn")])
def test_permanent_errors_not_retried(tmp_path: Path, error: Exception) -> None:
    backend = FakeBackend(error, _reply())
    client = _client(backend, tmp_path)
    with pytest.raises(type(error)):
        client.chat("glm", MSGS, max_tokens=10)
    assert len(backend.calls) == 1


def test_empty_answer_is_an_error_and_not_cached(tmp_path: Path) -> None:
    backend = FakeBackend(_reply("", "length"), _reply("<think>x</think>  "), _reply("fine"))
    client = _client(backend, tmp_path)
    with pytest.raises(EmptyAnswer, match="finish_reason=length"):
        client.chat("glm", MSGS, max_tokens=10)
    with pytest.raises(EmptyAnswer):
        client.chat("glm", MSGS, max_tokens=10)
    assert client.chat("glm", MSGS, max_tokens=10).text == "fine"


def test_truncated_flag(tmp_path: Path) -> None:
    client = _client(FakeBackend(_reply("half an ans", "length")), tmp_path)
    result = client.chat("glm", MSGS, max_tokens=10)
    assert result.truncated and result.text == "half an ans"


def test_argument_checks(tmp_path: Path) -> None:
    client = _client(FakeBackend(), tmp_path)
    with pytest.raises(ValueError):
        client.chat("glm", MSGS, max_tokens=0)
    with pytest.raises(ValueError):
        canonical_messages([{"role": "tool", "content": "x"}])
    with pytest.raises(ValueError):
        canonical_messages([])
    with pytest.raises(ValueError):
        SoclaasClient(FakeBackend(), "twin", None, limiter=RateLimiter(10), max_attempts=0)


def test_clean_answer_and_backoff() -> None:
    assert clean_answer("<mm:think>a\nb</mm:think>\n\nanswer ") == "answer"
    assert clean_answer("\n\nplain") == "plain"
    assert backoff_seconds(1) == 2.0 and backoff_seconds(3) == 8.0
    assert backoff_seconds(20) == 120.0 and backoff_seconds(1, 9.0) == 9.0


# --- rate limiter --------------------------------------------------------------

def test_rate_limiter_spaces_requests() -> None:
    now = [100.0]
    slept: list[float] = []

    def sleep(seconds: float) -> None:
        slept.append(seconds)
        now[0] += seconds

    limiter = RateLimiter(20, clock=lambda: now[0], sleep=sleep)
    for _ in range(4):
        limiter.acquire()
    assert slept == [3.0, 3.0, 3.0]
    now[0] += 10
    limiter.acquire()
    assert slept == [3.0, 3.0, 3.0]
    with pytest.raises(ValueError):
        RateLimiter(0)


def test_shared_limiter_is_process_wide() -> None:
    first = shared_limiter(20)
    assert shared_limiter(20) is first
    with pytest.raises(ValueError, match="runs at"):
        shared_limiter(10)


# --- OpenAI backend through a mock transport ----------------------------------

def _backend(handler) -> OpenAIBackend:
    http = httpx2.Client(transport=httpx2.MockTransport(handler))
    return OpenAIBackend(api_key=SECRET, base_url="https://gateway.invalid/v1", http_client=http)


def _completion(content: str, finish: str = "stop") -> dict:
    return {"id": "c1", "object": "chat.completion", "created": 1, "model": "glm-5.3-flash",
            "choices": [{"index": 0, "finish_reason": finish,
                         "message": {"role": "assistant", "content": content,
                                     "reasoning": "let me think"}}],
            "usage": {"prompt_tokens": 9, "completion_tokens": 20, "total_tokens": 29,
                      "completion_tokens_details": {"reasoning_tokens": 12}}}


def test_backend_parses_reply_and_sends_switch() -> None:
    seen: list[dict] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        seen.append(json.loads(request.content))
        assert request.headers["authorization"] == f"Bearer {SECRET}"
        return httpx2.Response(200, json=_completion("```python\nprint(1)\n```"))

    backend = _backend(handler)
    off = {"extra_body": {"chat_template_kwargs": {"enable_thinking": False}}}
    reply = backend.send("x-test-2", MSGS, 64, 0.0, off)
    assert reply.model == "glm-5.3-flash" and reply.reasoning_tokens == 12
    assert reply.reasoning_chars == len("let me think") and reply.finish_reason == "stop"
    assert seen[0]["chat_template_kwargs"] == {"enable_thinking": False}
    assert seen[0]["max_tokens"] == 64 and seen[0]["temperature"] == 0.0


@pytest.mark.parametrize(("status", "body", "error", "match"), [
    (429, {"error": "slow"}, TransientError, "rate_limit"),
    (502, {"error": "bad gateway"}, TransientError, "server_error"),
    (503, {"error": 'public model "x-test-9" is not configured'}, PermanentError, "trial ended"),
    (400, {"error": "bad request"}, PermanentError, "HTTP 400"),
    (401, {"error": f"key {SECRET} rejected"}, PermanentError, "HTTP 401"),
])
def test_backend_error_translation(status: int, body: dict, error: type, match: str) -> None:
    backend = _backend(lambda request: httpx2.Response(status, json=body,
                                                       headers={"retry-after": "7"}))
    with pytest.raises(error, match=match) as info:
        backend.send("m", MSGS, 8, 0.0, {})
    assert SECRET not in str(info.value)
    assert info.value.__cause__ is None and info.value.__suppress_context__
    if status == 429:
        assert info.value.retry_after == 7.0


@pytest.mark.parametrize(("status", "per_request"), [
    (400, True), (413, True), (422, True), (401, False), (403, False), (404, False)])
def test_backend_marks_request_level_refusals(status: int, per_request: bool) -> None:
    from pcb.llm.client import RequestRejected

    backend = _backend(lambda request: httpx2.Response(status, json={"error": "no"}))
    with pytest.raises(PermanentError) as info:
        backend.send("m", MSGS, 8, 0.0, {})
    assert isinstance(info.value, RequestRejected) is per_request


def test_backend_connection_and_timeout_errors() -> None:
    def refuse(request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ConnectError("refused", request=request)

    def slow(request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ReadTimeout("slow", request=request)

    with pytest.raises(ConnectionFailed, match="VPN") as info:
        _backend(refuse).send("m", MSGS, 8, 0.0, {})
    assert SECRET not in str(info.value)
    with pytest.raises(TransientError, match="timeout"):
        _backend(slow).send("m", MSGS, 8, 0.0, {})


def test_backend_needs_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SOCLAAS_API_KEY", raising=False)
    with pytest.raises(PermanentError, match="SOCLAAS_API_KEY"):
        OpenAIBackend(base_url="https://gateway.invalid/v1")
    monkeypatch.setenv("SOCLAAS_API_KEY", SECRET)
    monkeypatch.setenv("SOCLAAS_BASE_URL", " ")
    with pytest.raises(PermanentError, match="SOCLAAS_BASE_URL") as info:
        OpenAIBackend()
    assert SECRET not in str(info.value)
