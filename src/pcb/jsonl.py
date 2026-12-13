"""Resumable JSON-lines files (the pattern of ``pcb.g0``, with a free key).

A run appends one record per finished item and flushes, so a crash loses at
most the items in flight. On restart ``read_records`` returns what is done; a
truncated last line (killed job) is dropped and, by the owner of the file,
removed from it; a corrupt line in the middle is an error.
"""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any, TextIO

log = logging.getLogger(__name__)

Record = dict[str, Any]
KeyFn = Callable[[Record], Any]


def by_item_id(record: Record) -> str:
    return record["item_id"]


def read_records(path: str | os.PathLike, key: KeyFn = by_item_id,
                 repair: bool = True) -> dict[Any, Record]:
    """Records already written, by key; the last record wins for a repeated key.

    ``repair``: remove a truncated last line from the file. Only the run that
    owns the file may do that. A reader of another run's file passes False: it
    skips the line and leaves the file alone, because the owner may still be
    appending to it.
    """
    file = Path(path)
    if not file.exists():
        return {}
    lines = file.read_text(encoding="utf-8").splitlines(keepends=True)
    done: dict[Any, Record] = {}
    for i, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as err:
            if i != len(lines) - 1:
                raise ValueError(f"{file}:{i + 1}: corrupt line in the middle of the file") from err
            log.warning("%s truncated last line of %s", "dropping" if repair else "skipping",
                        file)
            if repair:
                file.write_text("".join(lines[:i]), encoding="utf-8")
            break
        done[key(record)] = record
    return done


def append_record(handle: TextIO, record: Record) -> None:
    """Write one record as one line and flush it to disk."""
    handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    handle.flush()


def rewrite_sorted(path: str | os.PathLike, records: Iterable[Record], sort_key: KeyFn) -> int:
    """Replace the file atomically with ``records`` in ``sort_key`` order."""
    file = Path(path)
    ordered = sorted(records, key=sort_key)
    tmp = file.with_name(file.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as handle:
        handle.writelines(json.dumps(record, ensure_ascii=False) + "\n" for record in ordered)
    tmp.replace(file)
    return len(ordered)


def write_json(path: str | os.PathLike, payload: Any) -> None:
    """Write pretty JSON atomically."""
    file = Path(path)
    tmp = file.with_name(file.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(file)
