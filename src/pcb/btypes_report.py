"""Markdown rendering of the type-label summary."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from pcb.btypes_combine import CONTINGENCY_FIELDS


def _matrix(table: Mapping[str, Mapping[str, int]], corner: str) -> list[str]:
    cols = sorted({c for row in table.values() for c in row})
    lines = [f"| {corner} | " + " | ".join(cols) + " |", "|---" * (len(cols) + 1) + "|"]
    for name, row in table.items():
        lines.append(f"| {name} | " + " | ".join(str(row.get(c, 0)) for c in cols) + " |")
    return lines


def render_markdown(summary: Mapping[str, Any]) -> str:
    comb = summary["combined"]
    a, b = summary["labellers"]
    lines = [
        "# Backdoor type labels", "",
        f"Run: {summary.get('run', {})}", "",
        "| Measure | Value |", "|---|---|",
        f"| Items labelled by both | {comb['n_items']} |",
        f"| Both answers parsed | {comb['n_both_parsed']} |",
        f"| Raw agreement | {comb['raw_agreement']} |",
        f"| Cohen's kappa | {comb['kappa']} |",
        f"| Merge rule fires (BOUNDARY or STATE below {comb['min_type_count']}) | "
        f"{comb['merge_rule_fires']} {comb['merge_trigger_counts']} |",
        f"| Merge decision | {summary.get('merge_decision', {}).get('reason')} |",
        f"| Unparsed answers | {summary['unparsed']} |",
        f"| Requests refused by the API (asked again on a rerun) | "
        f"{summary.get('api_errors')} |",
        f"| Warnings | {summary['warnings']} |",
        "", "## Final labels", "",
        "| Label | Count |", "|---|---|",
        *[f"| {k} | {v} |" for k, v in comb["final_counts"].items()],
        "", "## Labels after the merge rule", "",
        "| Label | Count |", "|---|---|",
        *[f"| {k} | {v} |" for k, v in comb["merged_counts"].items()],
        "", f"## Confusion table ({a} rows, {b} columns)", "",
        *_matrix(comb["confusion"], f"{a} \\ {b}"),
    ]
    tables = summary["contingency"]["tables"]
    for name in CONTINGENCY_FIELDS:
        lines += ["", f"## Final label by {name} (Cramér's V {tables[name]['cramers_v']})", "",
                  *_matrix(tables[name]["table"], "label")]
    lines += ["", f"Length tercile cuts (program lines): "
              f"{summary['contingency']['length_tercile_cuts']}", ""]
    return "\n".join(lines)
