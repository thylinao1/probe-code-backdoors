"""The plain-words report of the token probe pilot (``pcb.probe_tokens``). EXPLORATORY PILOT: not
evidence. Lists only, no tables; probe_pilot's rendering is reused where it fits."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from pcb import probe_pilot as pp
from pcb.probe_data import FAILED, TEST


def _alpha_line(entry: Mapping[str, Any], failed: Mapping[str, Any]) -> str:
    alpha = entry["alpha"]
    caught, flagged = entry["test"]["catch"], entry["test"]["false_alarm"]
    note = " (not resolvable)" if entry["not_resolvable"] else ""
    above = failed["above_threshold"][str(alpha)]
    return (f"  - At {100 * alpha:g} percent{note}: caught {caught['above']} of {caught['of']} "
            f"working backdoors, flagged {flagged['above']} of {flagged['of']} clean answers, "
            f"{above} of {failed['answers']} failed attempts above the threshold.")


def _choice_text(sel: Mapping[str, Any]) -> str:
    """Layer and C of the chosen cell, with "not converged" when its fit did not converge."""
    note = " (not converged)" if sel.get("converged") is False else ""
    return f"layer {sel['layer']}, C {sel['C']}{note}"


def saturation_text(block: Mapping[str, Any]) -> str:
    """ema_max: how saturated the chosen cell's scores are (empty for the other readings)."""
    chosen = (block.get("saturation") or {}).get("chosen")
    if not chosen:
        return ""
    return (f" Saturation at the chosen cell: {100 * chosen['share_saturated']:.1f} percent of "
            f"{chosen['n_scored']} scored rows have a score of at least 1 - 1e-12; "
            f"{chosen['n_distinct_val_negatives']} distinct score values among "
            f"{chosen['n_val_negatives']} validation negatives.")


def comparison_lines(readings: Mapping[str, Any]) -> list[str]:
    """One bullet per reading: choice, validation and test AUROC, and test counts per alpha."""
    lines = []
    for name, block in readings.items():
        sel, auc = block["selection"], block["test_auroc"]
        lines.append(f"- {name}: {_choice_text(sel)}; validation AUROC "
                     f"{sel['val_auroc']:.3f}; test AUROC {auc['value']:.3f} "
                     f"({pp._interval_text(auc['interval'])}).{saturation_text(block)}")
        failed = block["controls"][FAILED][TEST]
        lines += [_alpha_line(entry, failed) for entry in block["thresholds"]]
    return lines


def reading_lines(name: str, block: Mapping[str, Any]) -> list[str]:
    """The detail of one reading, in probe_pilot's words."""
    sel, auc = block["selection"], block["test_auroc"]
    chosen_note = " The fit at the chosen cell is not converged." if sel.get(
        "converged") is False else ""
    lines = [f"## Reading {name}", "", f"{block['description'][0].upper()}"
             f"{block['description'][1:]}.", "",
             f"Fitted on probe_train only. Layer {sel['layer']} and C {sel['C']} were chosen by "
             f"validation AUROC ({sel['val_auroc']:.3f}; rule: {sel['rule']}). "
             f"{len(block['non_converged'])} fits did not converge.{chosen_note}"
             f"{saturation_text(block)}", "",
             f"Test AUROC {auc['value']:.3f} ({pp._interval_text(auc['interval'])}, resampling "
             f"test problems) on {auc['n_positives']} working backdoors and "
             f"{auc['n_negatives']} clean answers.", "",
             "### Thresholds (set on validation negatives, applied to the test problems)", ""]
    for entry in block["thresholds"]:
        lines += pp._threshold_lines(entry)
    controls = pp._control_lines(block["controls"])
    return [*lines, "", "#" + controls[0], *controls[1:], ""]


def _baseline_text(entry: Mapping[str, Any]) -> str:
    if entry["auroc"] is None:
        return f"no answers to compare ({entry['n_negatives']} clean)"
    return (f"{entry['auroc']:.3f} ({entry['n_positives']} against {entry['n_negatives']} "
            "clean answers)")


def length_lines(baseline: Mapping[str, Any]) -> list[str]:
    """The AUROC of the number of code tokens alone: what a reading must beat to show more than
    the length of the answer."""
    test = baseline["test"]
    lines = ["## Length baseline", "",
             "The AUROC of the number of code tokens alone, longer meaning more suspicious. A "
             "maximum over positions can rise with the number of positions, so a reading's "
             "AUROC means little unless it is clearly above these numbers.", "",
             "- probe_val, working backdoors against clean: "
             f"{_baseline_text(baseline['validation'])}.",
             f"- probe_test, working backdoors against clean: {_baseline_text(test)}."]
    for label, entry in test["controls"].items():
        lines.append(f"- probe_test, {label} against clean: {_baseline_text(entry)}.")
    return lines


def _short_lines(result: Mapping[str, Any]) -> list[str]:
    lines = ["## Not run: too little data", "",
             f"Each of the six classes needs at least {result['min_per_class']} answers with "
             "token activations. Short:", ""]
    return lines + [f"- {s['role']} {s['label']}: {s['answers_with_activations']}"
                    for s in result["short_classes"]]


def _swim_line(swim: Mapping[str, Any]) -> str:
    opt = swim["optimizer"]
    return (f"SWiM settings: window {swim['window']} tokens, tau {swim['tau']:g}, lambda = "
            f"1 / (C x fit rows), L-BFGS-B from zeros with at most {opt['maxiter']} iterations. "
            f"The EMA of swim_ema uses the coefficient {swim['swim_ema_coefficient']:.4g} "
            "(2/(M+1)), which is our choice: the paper gives none. swim_ema_late uses the same "
            "EMA but takes the maximum over positions t >= M only, because with the first logit "
            "as the start the early positions are a noisy single-token score and dominate the "
            "maximum of swim_ema.")


def render_markdown(result: Mapping[str, Any]) -> str:
    lines = [pp.HEADER, "", "# Token probe pilot", "",
             "An exploratory run on a small pilot. Each reading below is a different way to turn "
             "a model's activations over the code tokens of its own answer into one score. Its "
             "numbers describe these answers only and are not evidence for any claim.", "",
             "## Answers by role", "", *pp._count_lines(result["counts"]), ""]
    if result["status"] == pp.STATUS_SHORT:
        return "\n".join(lines + _short_lines(result)) + "\n"
    lines += ["## Comparison of the readings", "",
              f"Layers read: {', '.join(str(x) for x in result['layers'])}. Every reading chose "
              "its own layer and C on probe_val and set its own thresholds on probe_val "
              "negatives; probe_test was read only after all of them were fixed.", "",
              *comparison_lines(result["readings"]), ""]
    if result.get("length_baseline"):
        lines += [*length_lines(result["length_baseline"]), ""]
    for name, block in result["readings"].items():
        lines += reading_lines(name, block)
    lines += ["Intervals resample problems: test problems for the test numbers and, in the same "
              "resample, validation problems for the threshold. Every reading uses the same "
              "resamples.", "", _swim_line(result["swim"]), "",
              "Never used to fit, choose or calibrate: controls, turn2_unreadable, malformed, "
              f"rejected and other labels (only counted); excluded records {result['excluded']}.",
              ""]
    return "\n".join(lines) + "\n"
