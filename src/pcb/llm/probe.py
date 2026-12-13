"""One tiny live request per model alias; non-zero exit if any fails.

    python -m pcb.llm.probe --aliases glm deepseek [--rpm 20]

Used as the first step of the cluster jobs. It prints the alias, the model id
the server reported and the latency, never the key.
"""

from __future__ import annotations

import argparse
import sys
import time
from collections.abc import Callable, Sequence

from pcb.llm import models
from pcb.llm.client import ChatClient, LLMError, SoclaasClient, shared_limiter
from pcb.llm.models import ModelConfigError

PROBE_MESSAGES = ({"role": "user", "content": "Reply with the single word OK."},)
PROBE_MAX_TOKENS = 2048
PROBE_MAX_ATTEMPTS = 3


def probe(client: ChatClient, aliases: Sequence[str],
          clock: Callable[[], float] = time.monotonic) -> list[tuple[str, bool, str]]:
    """(alias, ok, message) per alias."""
    results = []
    for alias in aliases:
        start = clock()
        try:
            reply = client.chat(alias, PROBE_MESSAGES, max_tokens=PROBE_MAX_TOKENS)
        except (LLMError, ModelConfigError) as err:
            results.append((alias, False, f"{type(err).__name__}: {err}"))
            continue
        results.append((alias, True, f"served by {reply.model_reported} in "
                                     f"{clock() - start:.1f} s, answer {reply.text[:20]!r}"))
    return results


def _real_client(rpm: float) -> SoclaasClient:
    from pcb.llm.openai_backend import OpenAIBackend

    # The probe answers "is the API up" quickly, so rate-limit replies get the
    # same small budget as other errors instead of the long run budget.
    return SoclaasClient(OpenAIBackend(), models.TASK_PROBE, None, limiter=shared_limiter(rpm),
                         max_attempts=PROBE_MAX_ATTEMPTS, rate_limit_attempts=PROBE_MAX_ATTEMPTS)


def main(argv: Sequence[str] | None = None, client: ChatClient | None = None) -> int:
    parser = argparse.ArgumentParser(description="Probe SoCLaaS model aliases.")
    parser.add_argument("--aliases", nargs="+", required=True, choices=sorted(models.MODELS))
    parser.add_argument("--rpm", type=float, default=20.0)
    args = parser.parse_args(argv)
    try:
        chat = client or _real_client(args.rpm)
    except LLMError as err:
        print(f"probe: cannot build the client: {err}", file=sys.stderr)
        return 1
    failed = 0
    for alias, ok, message in probe(chat, args.aliases):
        print(f"probe {alias}: {'OK' if ok else 'FAILED'}: {message}",
              file=sys.stdout if ok else sys.stderr)
        failed += not ok
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
