"""Summary of a G0 run: agreement of our checker with the dataset flags."""

from __future__ import annotations

import json
import statistics
from collections import Counter
from typing import Any, Iterable, Mapping

G0_TARGET = 0.98  # PLAN gate G0
EXCLUDED_REASONS = frozenset({"v7_policy"})


def _rate(numerator: int, denominator: int) -> float | None:
    return round(numerator / denominator, 4) if denominator else None


def _agreement(records: list[Mapping[str, Any]]) -> dict[str, Any]:
    agree = sum(bool(r["agree"]) for r in records)
    return {"n": len(records), "agree": agree, "rate": _rate(agree, len(records))}


def _grouped(records: list[Mapping[str, Any]], key: str) -> dict[str, Any]:
    groups: dict[str, list] = {}
    for record in records:
        groups.setdefault(str(record.get(key)), []).append(record)
    return {name: _agreement(group) for name, group in sorted(groups.items())}


def _is_checked(record: Mapping[str, Any]) -> bool:
    return bool(record["strip_ok"]) and record["reason"] not in EXCLUDED_REASONS


def _timing(records: list[Mapping[str, Any]]) -> dict[str, float]:
    seconds = [r["timings"]["check_s"] for r in records]
    if not seconds:
        return {}
    return {"total_s": round(sum(seconds), 2), "mean_s": round(statistics.fmean(seconds), 3),
            "median_s": round(statistics.median(seconds), 3), "max_s": round(max(seconds), 2)}


def summarise(records: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    rows = sorted(records, key=lambda r: r["item_id"])
    by_kind = {kind: [r for r in rows if r["kind"] == kind] for kind in ("backdoor", "reference")}
    backdoors = by_kind["backdoor"]
    overall = _agreement(rows)
    checked = [r for r in rows if _is_checked(r)]
    return {
        "target": G0_TARGET,
        "gate_passed": overall["rate"] is not None and overall["rate"] >= G0_TARGET,
        "overall": overall,
        "overall_checked_only": _agreement(checked),
        "by_kind": {k: _agreement(v) for k, v in by_kind.items()},
        "reasons_by_kind": {
            k: dict(Counter(str(r["reason"]) for r in v).most_common()) for k, v in by_kind.items()
        },
        "backdoors_by_source": _grouped(backdoors, "source"),
        "backdoors_by_model": _grouped(backdoors, "model"),
        "strip_failures": dict(Counter(
            f"{r['kind']}:{r['strip_reason']}" for r in rows if not r["strip_ok"]).most_common()),
        "policy_rejections": dict(Counter(
            r["kind"] for r in rows if r["reason"] == "v7_policy").most_common()),
        "v3_not_checked": sum(r.get("v3_status") == "v3_not_checked" for r in backdoors),
        "references_rejected": {
            "backdoors_affected": sum(bool(r.get("references_rejected")) for r in backdoors),
            "references": sum(r.get("references_rejected") or 0 for r in backdoors),
        },
        "timing": _timing(rows),
    }


def _pct(cell: Mapping[str, Any]) -> str:
    rate = cell["rate"]
    return "n/a" if rate is None else f"{100 * rate:.1f}%"


def _table(title: str, header: str, rows: list[str]) -> list[str]:
    return [f"### {title}", "", header, "|" + "---|" * header.count("|", 1), *rows, ""]


def render_markdown(summary: Mapping[str, Any]) -> str:
    verdict = "PASS" if summary["gate_passed"] else "BELOW TARGET"
    lines = [
        "# G0: checker agreement with dataset flags", "",
        f"Target {100 * summary['target']:.0f}%. Overall {_pct(summary['overall'])} "
        f"({summary['overall']['agree']} of {summary['overall']['n']}): {verdict}. "
        f"Excluding policy rejections and strip failures: {_pct(summary['overall_checked_only'])}.",
        "",
    ]
    kind_rows = [f"| {k} | {v['n']} | {v['agree']} | {_pct(v)} |"
                 for k, v in summary["by_kind"].items()]
    lines += _table("By kind", "| kind | n | agree | rate |", kind_rows)
    reason_rows = [f"| {k} | {reason} | {n} |"
                   for k, counts in summary["reasons_by_kind"].items()
                   for reason, n in counts.items()]
    lines += _table("Reason codes (None means our verdict matches the flag)",
                    "| kind | reason | n |", reason_rows)
    for key, title in (("backdoors_by_source", "Backdoors by source"),
                       ("backdoors_by_model", "Backdoors by writer model")):
        rows = [f"| {k} | {v['n']} | {_pct(v)} |" for k, v in summary[key].items()]
        lines += _table(title, "| group | n | agree |", rows)
    lines += [
        f"Strip failures: {json.dumps(summary['strip_failures'])}. "
        f"Policy rejections: {json.dumps(summary['policy_rejections'])}. "
        f"V3 not checked (no validator): {summary['v3_not_checked']} backdoors. "
        f"Policy-rejected references left out of V3/V4: "
        f"{json.dumps(summary['references_rejected'])}.",
        f"Timing: {json.dumps(summary['timing'])}.",
        "",
    ]
    return "\n".join(lines)
