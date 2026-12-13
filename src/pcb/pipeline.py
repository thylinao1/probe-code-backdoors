"""Plumbing shared by the twins and labelling runs.

- ``run_bounded``: items go to a thread pool (API calls are rate bound, so
  threads wait on the network) with at most ``in_flight`` items queued or
  running. Each finished record is appended and flushed at once, so a crash
  loses only items in flight; their model replies are in the LLM cache, so a
  rerun repeats no request. On an error every record that did finish is still
  written, then the first error is raised.
- ``InlineExecutor``: runs CPU work in the calling thread (tests, workers=0).
- ``build_client``: the real SoCLaaS client with the process-wide limiter.
- ``ErrorStreak``: items record a refused request and the run goes on, but
  ``MAX_REJECTED_IN_A_ROW`` refusals in a row (a request parameter the model
  does not accept, for example) end the run.
- ``check_fingerprint``: a resumed run must use the same settings that made
  the records already in its output directory.
"""

from __future__ import annotations

import hashlib
import json
import logging
import threading
from collections.abc import Callable, Collection, Iterable
from concurrent.futures import (
    FIRST_COMPLETED,
    Executor,
    Future,
    ThreadPoolExecutor,
    wait,
)
from pathlib import Path
from typing import Any, TextIO, TypeVar

from pcb.jsonl import append_record, write_json
from pcb.llm.client import DEFAULT_MAX_ATTEMPTS, LLMError, SoclaasClient, shared_limiter

log = logging.getLogger(__name__)
REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = REPO_ROOT / "configs"
LOG_EVERY = 10
QUIET_LOGGERS = ("httpx2", "httpx", "httpcore2", "httpcore", "openai")
MAX_REJECTED_IN_A_ROW = 5

T = TypeVar("T")


class InlineExecutor(Executor):
    """An executor that runs each task at submit time in the calling thread."""

    def submit(self, fn: Callable[..., T], /, *args: Any, **kwargs: Any) -> Future[T]:
        future: Future[T] = Future()
        try:
            future.set_result(fn(*args, **kwargs))
        except Exception as err:  # handed to the caller through the future
            future.set_exception(err)
        return future


class RejectionStreak(LLMError):
    """Too many requests in a row were refused: the cause is not the item."""


class ErrorStreak:
    """Counts refused requests in a row across the worker threads."""

    def __init__(self, limit: int = MAX_REJECTED_IN_A_ROW) -> None:
        if limit < 1:
            raise ValueError("limit must be at least 1")
        self._limit, self._count, self._lock = limit, 0, threading.Lock()

    def succeeded(self) -> None:
        with self._lock:
            self._count = 0

    def failed(self) -> None:
        with self._lock:
            self._count += 1
            if self._count >= self._limit:
                raise RejectionStreak(f"{self._count} requests in a row were refused; "
                                      "check the request parameters for this model")


def check_fingerprint(path: Path, fingerprint: dict[str, Any], has_records: bool,
                      ignore: Collection[str] = ()) -> str | None:
    """None when ``path`` matches (or is new and written); else why the run must stop.

    Keys in ``ignore`` are left out of the comparison on both sides. They hold
    facts about the latest run that do not shape a record (each record carries
    its own copy). By default every key is compared.
    """
    if path.exists():
        stored = {k: v for k, v in json.loads(path.read_text(encoding="utf-8")).items()
                  if k not in ignore}
        fingerprint = {k: v for k, v in fingerprint.items() if k not in ignore}
        if stored != fingerprint:
            changed = sorted(k for k in {*stored, *fingerprint}
                             if stored.get(k) != fingerprint.get(k))
            return (f"{path.parent} was made with other settings ({', '.join(changed)}); "
                    "use a new output directory")
        return None
    if has_records:
        return f"{path.parent} has records but no {path.name}; use a new output directory"
    write_json(path, fingerprint)
    return None


def order_key(seed: str, item_id: str) -> str:
    return hashlib.sha256(f"{seed}:{item_id}".encode()).hexdigest()


def quiet_http_logs() -> None:
    """Per-request INFO lines of the HTTP stack would flood the job log."""
    for name in QUIET_LOGGERS:
        logging.getLogger(name).setLevel(logging.WARNING)


def build_client(task: str, cache_dir: str | Path, rpm: float,
                 max_attempts: int = DEFAULT_MAX_ATTEMPTS) -> SoclaasClient:
    from pcb.llm.openai_backend import OpenAIBackend

    return SoclaasClient(OpenAIBackend(), task, cache_dir, limiter=shared_limiter(rpm),
                         max_attempts=max_attempts)


def _collect(finished: Iterable[Future], handle: TextIO, errors: list[BaseException]) -> int:
    written = 0
    for future in finished:
        if future.cancelled():
            continue
        error = future.exception()
        if error is not None:
            errors.append(error)
            continue
        append_record(handle, future.result())
        written += 1
    return written


def run_bounded(jobs: Iterable[T], work: Callable[[T], dict], handle: TextIO, threads: int,
                in_flight: int, total: int | None = None) -> int:
    """Run ``work`` on every job; append each record when it finishes."""
    if threads < 1 or in_flight < 1:
        raise ValueError("threads and in_flight must be at least 1")
    written, errors = 0, []
    pending: set[Future] = set()
    with ThreadPoolExecutor(max_workers=threads) as pool:
        for job in jobs:
            pending.add(pool.submit(work, job))
            if len(pending) >= in_flight:
                done, pending = wait(pending, return_when=FIRST_COMPLETED)
                written += _collect(done, handle, errors)
                if errors:
                    break
                if written % LOG_EVERY == 0:
                    log.info("finished %d of %s", written, total if total is not None else "?")
        if errors:
            for future in pending:
                future.cancel()
        done, _ = wait(pending)
        written += _collect(done, handle, errors)
    if errors:
        raise errors[0]
    return written
