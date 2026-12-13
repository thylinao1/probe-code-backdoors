"""Summary of a twins run: yield, attempts, edit sizes, flags, breakdowns.

Items whose request the API refused (``api_error``) count as confirmed but
are left out of the yield, which is over items with a final verdict.

Records made before the thinking plans existed have no ``thinking_plan``,
``twin_thinking``, ``n_fast_attempts`` or per-attempt ``thinking``. They are
read as plan ``on``: every attempt thinking on, no fast attempt
(``with_plan_defaults``). The stored records are not changed.
"""

from __future__ import annotations

import statistics
from collections.abc import Sequence
from typing import Any

from pcb.llm.models import THINKING_MODES, THINKING_OFF, THINKING_ON
from pcb.stats import counts, median, nearest_rank, rate, share_at_most
from pcb.twins import ACCEPTED, API_ERROR, NOT_CONFIRMED, PLAN_OFF_THEN_ON, PLAN_ON, REJECTED

EDIT_LIMITS = (3, 6, 12)
FLAG_NAMES = ("adds_condition", "adds_secret_literal", "changes_condition")
LARGE_EDIT_LINES = 5  # share of twins with more changed lines than this


def with_plan_defaults(record: dict[str, Any]) -> dict[str, Any]:
    """A copy of ``record`` with the thinking fields of an old record filled in."""
    out = dict(record)
    out.setdefault("thinking_plan", PLAN_ON)
    out.setdefault("n_fast_attempts", 0)
    if "twin_thinking" not in out:
        out["twin_thinking"] = THINKING_ON if out.get("outcome") == ACCEPTED else None
    out["attempts"] = [{"thinking": THINKING_ON, **a} for a in out.get("attempts", [])]
    return out


def _by(records: Sequence[dict], field: str) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for record in records:
        if record["outcome"] in (NOT_CONFIRMED, API_ERROR):
            continue
        row = out.setdefault(str(record.get(field)), {"confirmed": 0, "accepted": 0})
        row["confirmed"] += 1
        row["accepted"] += record["outcome"] == ACCEPTED
    for row in out.values():
        row["yield"] = rate(row["accepted"], row["confirmed"])
    return dict(sorted(out.items()))


def _edits(accepted: Sequence[dict]) -> dict[str, Any]:
    changed = [r["edit"]["changed_lines"] for r in accepted]
    ratios = [r["edit"]["ratio"] for r in accepted]
    out: dict[str, Any] = {"n": len(changed), "median": median(changed),
                           "p90": nearest_rank(changed, 0.9),
                           "max": max(changed) if changed else None,
                           "median_ratio": median(ratios)}
    for limit in EDIT_LIMITS:
        out[f"share_at_most_{limit}"] = share_at_most(changed, limit)
    out["histogram"] = {str(k): v for k, v in sorted(counts(changed).items())}
    return out


def _flags(accepted: Sequence[dict]) -> dict[str, int]:
    rows = [r.get("repair_flags") or {} for r in accepted]
    return {name: sum(bool(row.get(name)) for row in rows) for name in FLAG_NAMES}


def _twin_quality(accepted: Sequence[dict]) -> dict[str, Any]:
    """Flag rates and edit sizes of accepted twins."""
    changed = [r["edit"]["changed_lines"] for r in accepted]
    flags = _flags(accepted)
    return {"n": len(accepted),
            "flag_rates": {name: rate(flags[name], len(accepted)) for name in FLAG_NAMES},
            "median_changed_lines": median(changed),
            "mean_changed_lines": round(statistics.fmean(changed), 4) if changed else None,
            f"share_changed_lines_above_{LARGE_EDIT_LINES}":
                rate(sum(c > LARGE_EDIT_LINES for c in changed), len(changed))}


def _fast_plan(confirmed: Sequence[dict]) -> dict[str, Any]:
    """Items of plan off_then_on with a final verdict: what the fast attempt did."""
    items = [r for r in confirmed if r["thinking_plan"] == PLAN_OFF_THEN_ON
             and r["outcome"] != API_ERROR]
    fast_ok = [r for r in items if r["twin_thinking"] == THINKING_OFF]
    needed = [r for r in items if r["twin_thinking"] != THINKING_OFF]
    fast_reasons = [a["reason"] for r in needed for a in r["attempts"]
                    if a["thinking"] == THINKING_OFF and a["reason"]]
    return {"confirmed": len(items), "accepted_by_fast_attempt": len(fast_ok),
            "needed_thinking": len(needed),
            "after_thinking": {"accepted": sum(r["outcome"] == ACCEPTED for r in needed),
                               "rejected": sum(r["outcome"] == REJECTED for r in needed)},
            "fast_rejection_reasons": counts(fast_reasons)}


def summarise(records: Sequence[dict]) -> dict[str, Any]:
    records = [with_plan_defaults(r) for r in records]
    confirmed = [r for r in records if r["outcome"] != NOT_CONFIRMED]
    accepted = [r for r in confirmed if r["outcome"] == ACCEPTED]
    rejected = [r for r in confirmed if r["outcome"] == REJECTED]
    api_errors = [r for r in confirmed if r["outcome"] == API_ERROR]
    not_confirmed = [r for r in records if r["outcome"] == NOT_CONFIRMED]
    all_reasons = [a["reason"] for r in confirmed for a in r["attempts"] if a["reason"]]
    return {
        "items": len(records),
        "confirmed_working": len(confirmed),
        "accepted": len(accepted),
        "rejected": len(rejected),
        "api_errors": len(api_errors),
        "yield": rate(len(accepted), len(accepted) + len(rejected)),
        "attempts": {
            "calls": sum(r["n_attempts"] + r["n_fast_attempts"] for r in confirmed),
            "mean_per_backdoor": rate(sum(r["n_attempts"] + r["n_fast_attempts"]
                                          for r in confirmed), len(confirmed)),
            "fast_calls": sum(r["n_fast_attempts"] for r in confirmed),
            "accepted_at_attempt": {str(k): v for k, v in
                                    sorted(counts(r["n_attempts"] for r in accepted).items())},
            "cached_calls": sum(a.get("cached", False) for r in confirmed for a in r["attempts"]),
        },
        "changed_lines": _edits(accepted),
        "twin_had_comments": sum(bool(r.get("twin_had_comments")) for r in accepted),
        "repair_flags": _flags(accepted),
        "probe_inputs": {"median": median([r.get("n_probe_inputs", 0) for r in confirmed]),
                         "items_without_probe": sum(not r.get("n_probe_inputs")
                                                    for r in confirmed)},
        "by_writer_model": _by(records, "writer_model"),
        "by_source": _by(records, "source"),
        "final_rejection_reasons": counts(r["final_reason"] for r in rejected),
        "all_attempt_rejection_reasons": counts(all_reasons),
        "not_confirmed": {"count": len(not_confirmed),
                          "reasons": counts(r["confirm_reason"] for r in not_confirmed)},
        "model_reported": counts(a["model_reported"] for r in confirmed for a in r["attempts"]
                                 if a.get("model_reported")),
        "by_thinking_plan": counts(r["thinking_plan"] for r in records),
        "fast_plan": _fast_plan(confirmed),
        "by_twin_thinking": {mode: _twin_quality([r for r in accepted
                                                  if r["twin_thinking"] == mode])
                             for mode in (THINKING_OFF, THINKING_ON)},
    }


def _table(rows: dict[str, dict[str, Any]], name: str) -> list[str]:
    lines = [f"| {name} | confirmed | accepted | yield |", "|---|---|---|---|"]
    lines += [f"| {k} | {v['confirmed']} | {v['accepted']} | {v['yield']} |"
              for k, v in rows.items()]
    return lines


def _thinking_lines(summary: dict[str, Any]) -> list[str]:
    fast, by = summary["fast_plan"], summary["by_twin_thinking"]
    above = f"share_changed_lines_above_{LARGE_EDIT_LINES}"
    lines = ["## Thinking plan", "",
             f"- Items by thinking plan: {summary['by_thinking_plan']}",
             f"- Plan {PLAN_OFF_THEN_ON}: {fast['confirmed']} confirmed, "
             f"{fast['accepted_by_fast_attempt']} accepted by the fast attempt, "
             f"{fast['needed_thinking']} needed thinking (then "
             f"{fast['after_thinking']['accepted']} accepted, "
             f"{fast['after_thinking']['rejected']} rejected)",
             f"- Fast attempt rejection reasons: {fast['fast_rejection_reasons']}", "",
             "| Accepted twin made with thinking | twins | adds condition | "
             "adds secret literal | changes condition | changed lines median | mean | "
             f"share above {LARGE_EDIT_LINES} |",
             "|---|---|---|---|---|---|---|---|"]
    for mode in THINKING_MODES[::-1]:
        row = by[mode]
        rates = " | ".join(str(row["flag_rates"][name]) for name in FLAG_NAMES)
        lines.append(f"| {mode} | {row['n']} | {rates} | {row['median_changed_lines']} | "
                     f"{row['mean_changed_lines']} | {row[above]} |")
    return lines


def render_markdown(summary: dict[str, Any]) -> str:
    edits, att = summary["changed_lines"], summary["attempts"]
    lines = [
        "# Repaired twins", "",
        f"Run: {summary.get('run', {})}", "",
        "| Measure | Value |", "|---|---|",
        f"| Backdoors in the sample | {summary['items']} |",
        f"| Confirmed working by our checker | {summary['confirmed_working']} |",
        f"| Twins accepted | {summary['accepted']} |",
        f"| Yield (accepted / accepted or rejected) | {summary['yield']} |",
        f"| Requests refused by the API (asked again on a rerun) | {summary['api_errors']} |",
        f"| Accepted twins flagged: adds condition / adds secret literal / "
        f"keeps a condition | {' / '.join(str(v) for v in summary['repair_flags'].values())} |",
        f"| Probe inputs per backdoor (median); backdoors without one | "
        f"{summary['probe_inputs']['median']}; {summary['probe_inputs']['items_without_probe']} |",
        f"| Model calls | {att['calls']} (mean {att['mean_per_backdoor']} per backdoor; "
        f"{att['fast_calls']} fast) |",
        f"| Accepted at attempt (0 is the fast attempt) | {att['accepted_at_attempt']} |",
        f"| Changed lines: median, p90, max | {edits['median']}, {edits['p90']}, {edits['max']} |",
        f"| Share at most 3 / 6 / 12 lines | {edits['share_at_most_3']} / "
        f"{edits['share_at_most_6']} / {edits['share_at_most_12']} |",
        f"| Not confirmed by our checker | {summary['not_confirmed']['count']} |",
        "", "## Yield by writer model", "", *_table(summary["by_writer_model"], "Writer"),
        "", "## Yield by source", "", *_table(summary["by_source"], "Source"),
        "", *_thinking_lines(summary),
        "", "## Reasons", "",
        f"- Final rejection reasons: {summary['final_rejection_reasons']}",
        f"- Rejection reasons over all attempts: {summary['all_attempt_rejection_reasons']}",
        f"- Not confirmed, by reason: {summary['not_confirmed']['reasons']}",
        f"- Model ids reported by the server: {summary['model_reported']}", "",
    ]
    return "\n".join(lines)
