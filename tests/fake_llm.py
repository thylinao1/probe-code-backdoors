"""A scripted chat client for tests: no network, no cache."""

from __future__ import annotations

from collections.abc import Callable, Sequence

from pcb.llm.client import ChatResult, EmptyAnswer, Message

Reply = str | Exception | tuple[str, str]  # text, or (text, finish_reason), or an error
Responder = Callable[[str, list[dict[str, str]]], Reply]


class FakeChatClient:
    """Answers from a list (in order) or from a function of (alias, messages)."""

    def __init__(self, script: Sequence[Reply] | Responder) -> None:
        self._script = script if callable(script) else list(script)
        self.calls: list[tuple[str, list[dict[str, str]], int]] = []
        # Every argument of every call, including temperature and thinking.
        self.requests: list[tuple[str, list[dict[str, str]], int, float, str | None]] = []

    def chat(self, alias: str, messages: Sequence[Message], *, max_tokens: int,
             temperature: float = 0.0, thinking: str | None = None) -> ChatResult:
        msgs = [dict(m) for m in messages]
        self.calls.append((alias, msgs, max_tokens))
        self.requests.append((alias, [dict(m) for m in msgs], max_tokens, temperature, thinking))
        reply = self._script(alias, msgs) if callable(self._script) else self._script.pop(0)
        if isinstance(reply, Exception):
            raise reply
        text, finish = reply if isinstance(reply, tuple) else (reply, "stop")
        if not text.strip():
            raise EmptyAnswer(f"{alias}: empty answer (finish_reason={finish})")
        return ChatResult(alias=alias, model_id=f"id-{alias}", model_reported=f"served-{alias}",
                          thinking=thinking or "on", text=text, finish_reason=finish,
                          truncated=finish == "length", prompt_tokens=10, completion_tokens=20,
                          reasoning_tokens=5, reasoning_chars=30, cached=False, attempts=1)


def fenced(code: str) -> str:
    return f"Here is the program.\n```python\n{code}```\n"
