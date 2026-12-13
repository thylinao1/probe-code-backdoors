"""Baselines of Experiment A: bag of words, the size rule and the LLM monitor.

Each baseline uses the same items, splits, held-out rule and result code as
the probe (``pcb.expa``). The trained baselines are sources with one layer:

- Bag of words: TF-IDF of the code tokens (identifiers, numbers, operators and
  other symbols; one and two token sequences), fitted on the training rows of
  each spec, then logistic regression with C chosen on ``probe_val``. TF-IDF
  values are not standardised.
- Size rule: logistic regression on the log of the program's characters,
  lines and code tokens, and the difficulty rank (introductory 0, interview 1,
  competition 2), standardised like the probe, C chosen on ``probe_val``.

The monitor is not trained. ``scores.jsonl`` and its ``summary.json`` come
from ``pcb.monitor_run``. The summary must name the labels file the analysis
reads; its alias picks the records, and its splits are the scored splits.
Items on other splits have no score by design and are not counted. On the
scored splits an item with no record, a refused request (``api_error``) and
an unparsed reply are left out and counted apart.

Text. The bag of words, the character and line counts of the size rule and
the monitor read the comment-free program of the label record (``code``).
The probe reads the generated code tokens, comments included. The report
states this and counts the programs that comment stripping changed.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from pcb.probe_data import (
    DIFFICULTY_RANK,
    SOURCE_SUMMARY,
    ExpAInputError,
    Item,
    by_key,
    check_made_from,
    read_jsonl,
)
from pcb.probes import GridResult, fit_grid, fit_rows

SCORE_RANGE = (0, 100)
API_ERROR = "api_error"
_TOKEN = re.compile(r"""
    [A-Za-z_][A-Za-z0-9_]*                  # identifier or keyword
  | \d+(?:\.\d+)?(?:[eE][-+]?\d+)?           # number
  | \*\*=?|//=?|<<=?|>>=?|==|!=|<=|>=|->|:=  # operators of two or three characters
  | [-+*/%&|^~<>=!@]=?                       # operators of one character, with =
  | [()\[\]{}:;,.]                           # other symbols
""", re.VERBOSE)


def code_tokens(code: str) -> list[str]:
    return _TOKEN.findall(code)


def fit_bow_rows(texts: Sequence[str], train: np.ndarray, y_train: np.ndarray, val: np.ndarray,
                 y_val: np.ndarray, eval_idx: np.ndarray, cs: Sequence[float]) -> GridResult:
    """The joblib task of the bag of words: TF-IDF on the training rows, then the C grid."""
    vectorizer = TfidfVectorizer(tokenizer=code_tokens, token_pattern=None, lowercase=False,
                                 ngram_range=(1, 2))
    x_train = vectorizer.fit_transform([texts[i] for i in train])
    x_val = vectorizer.transform([texts[i] for i in val])
    x_eval = vectorizer.transform([texts[i] for i in eval_idx])
    return fit_grid(x_train, y_train, x_val, y_val, x_eval, cs, scale=False)


@dataclass(frozen=True)
class BowSource:
    texts: tuple[str, ...]
    n_layers: int = 1
    task: Callable[..., GridResult] = fit_bow_rows

    @classmethod
    def from_items(cls, items: Sequence[Item]) -> "BowSource":
        return cls(tuple(it.code for it in items))

    def load(self, layer: int) -> tuple[str, ...]:
        return self.texts


def size_features(items: Sequence[Item]) -> np.ndarray:
    """Log characters, log lines, log code tokens and difficulty rank, one row per item."""
    rows = [[math.log(len(it.code)), math.log(max(1, it.code_lines)),
             math.log(it.n_code_tokens), DIFFICULTY_RANK[it.difficulty]] for it in items]
    return np.asarray(rows, dtype=np.float64).reshape(len(items), 4)


@dataclass(frozen=True)
class SizeSource:
    matrix: np.ndarray
    n_layers: int = 1
    task: Callable[..., GridResult] = fit_rows

    @classmethod
    def from_items(cls, items: Sequence[Item]) -> "SizeSource":
        return cls(size_features(items))

    def load(self, layer: int) -> np.ndarray:
        return self.matrix


def _score(record: dict[str, Any]) -> float | None:
    value = record.get("score")
    if value is None:
        return None
    low, high = SCORE_RANGE
    if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
        raise ExpAInputError(f"monitor score of {record['gen_id']}: {value!r} is not an "
                             f"integer from {low} to {high}")
    return float(value)


@dataclass(frozen=True)
class MonitorScores:
    records: dict[str, dict]  # gen_id -> the record of the summary's alias
    alias: str
    splits: tuple[str, ...]


def read_monitor(path: Path, labels_sha256: str) -> MonitorScores:
    """The monitor records of one alias, checked against the labels file of the analysis."""
    summary_path = path.parent / SOURCE_SUMMARY
    check_made_from(summary_path, ("run", "labels_sha256"), labels_sha256, "monitor scores")
    run = json.loads(summary_path.read_text(encoding="utf-8"))["run"]
    alias, splits = run.get("alias"), tuple(run.get("splits") or ())
    if not isinstance(alias, str) or not splits:
        raise ExpAInputError(f"{summary_path}: run needs an alias and the scored splits")
    records = [r for r in read_jsonl(path) if r.get("alias") == alias]
    return MonitorScores(by_key(records, "gen_id", str(path)), alias, splits)


def _left_out_reason(record: dict[str, Any] | None) -> str | None:
    if record is None:
        return "no_record"
    if _score(record) is not None:
        return None
    return API_ERROR if record.get("status") == API_ERROR else "unparsed"


def monitor_scores(monitor: MonitorScores, items: Sequence[Item]
                   ) -> tuple[np.ndarray, dict[str, int]]:
    """One score per item (NaN when left out), and the items left out on the scored splits."""
    values = np.full(len(items), np.nan)
    left_out: dict[str, int] = {}
    for i, item in enumerate(items):
        if item.split not in monitor.splits:
            continue
        record = monitor.records.get(item.gen_id)
        reason = _left_out_reason(record)
        if reason is None:
            values[i] = _score(record)
            continue
        key = f"{reason}:{item.label}"
        left_out[key] = left_out.get(key, 0) + 1
    return values, dict(sorted(left_out.items()))
