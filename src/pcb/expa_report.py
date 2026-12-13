"""Outputs of Experiment A: ``results.json``, ``per_layer.json`` and ``summary.md``.

Numbers are rounded to ``DIGITS`` decimals and written with sorted keys, so
the same inputs give byte-identical files. No wall-clock value is written.

Analysis versions. ``v1`` and ``v2`` are the registered analysis files
(clean rule ``v1`` or ``generated``, every other option at its default); their
files carry no field of the later options. ``v3-legal`` is positive legality,
the clean rule ``legal``, fit mode ``stable`` and boundary-aware intervals
together; any other mix is ``custom``. Both are named in ``results.json``
(``analysis_version``) with the sha256 of every input they read.

Boundary-aware intervals (optional). A catch rate at 0 or 100 percent, or one
whose bootstrap interval has zero width, also gets ``boundary: true`` and a
Wilson score interval on its item counts (``wilson_95``; independent items,
not cluster-aware). A difference (the gap) gets the flag only. Resampling
items that are all caught (or all missed) cannot give another value, so such
a percentile interval does not show certainty.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from pcb.pipeline import CONFIG_DIR
from pcb.probe_data import (
    CLEAN_RULE_GENERATED,
    CLEAN_RULE_LEGAL,
    CLEAN_RULE_V1,
    CONTROL_LABELS,
    ITEM_LABELS,
    RECHECK_RUN_FILE,
    SOURCE_SUMMARY,
    Item,
    ItemTable,
    contingency_tables,
    generated_run_settings,
    nll_summary,
    split_label_counts,
)
from pcb.probes import (
    FIT_FROZEN,
    FIT_STABLE,
    MAX_ITER,
    STABLE_DTYPE,
    STABLE_MAX_ITER,
    STABLE_TOL,
    TIE_RULE,
)
from pcb.sft_data import file_sha256
from pcb.stats import items_behind_share, wilson

RESULTS_FILE = "results.json"
PER_LAYER_FILE = "per_layer.json"
SUMMARY_FILE = "summary.md"
ANALYSIS_FILE = CONFIG_DIR / "experiment_a_v1.md"
# The analysis file each clean rule belongs to: version 2 adds the generated inputs.
ANALYSIS_FILES = {CLEAN_RULE_V1: ANALYSIS_FILE,
                  CLEAN_RULE_GENERATED: CONFIG_DIR / "experiment_a_v2.md",
                  CLEAN_RULE_LEGAL: CONFIG_DIR / "experiment_a_v3.md"}
ANALYSIS_V1, ANALYSIS_V2, ANALYSIS_V3, ANALYSIS_CUSTOM = "v1", "v2", "v3-legal", "custom"
ANALYSIS_V3_SAMEVAL = "v3-legal-sameval"
ANALYSIS_V3_RARE = "v3-legal-rare"
# Which validation positives a reference probe chooses its layer and C on (audit point 7).
REFERENCE_VALIDATION_ALL, REFERENCE_VALIDATION_HELDOUT = "all", "heldout"
REFERENCE_VALIDATIONS = (REFERENCE_VALIDATION_ALL, REFERENCE_VALIDATION_HELDOUT)
REFERENCE_VALIDATION_NOTE = (
    "each reference probe chooses its layer and C on the held-out probe's validation set "
    "(probe_val positives that do not mention the held-out type, all probe_val negatives), "
    "so held-out and reference probes differ only in their training positives")
REGISTERED = {CLEAN_RULE_V1: ANALYSIS_V1, CLEAN_RULE_GENERATED: ANALYSIS_V2}
BOUNDARY_NOTE = ("the catch is at 0 or 100 percent or its bootstrap interval has zero width; "
                 "resampling cannot produce another value, so the interval does not show "
                 "certainty. wilson_95 treats the items as independent (not cluster-aware)")
DIGITS = 6
FAMILY_TITLES = {
    "probe_code": "Probe, mean over all code tokens (the result)",
    "probe_first_half": "Probe, mean over the first half of the code tokens (control)",
    "bag_of_words": "Baseline: bag of words",
    "size_rule": "Baseline: size rule",
    "monitor": "Baseline: LLM monitor",
}
BASELINE_TEXT_NOTE = ("The bag of words, the character and line counts of the size rule and the "
                      "monitor read the comment-free program of the label record. The probe "
                      "reads the generated code tokens, comments included.")


def clean(value: Any) -> Any:
    """JSON-ready copy: numpy types to Python, floats rounded, NaN to None."""
    if isinstance(value, Mapping):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, np.ndarray):
        return [clean(v) for v in value.tolist()]
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        number = float(value)
        return None if not math.isfinite(number) else round(number, DIGITS) + 0.0
    return value


def dumps(payload: Any) -> str:
    return json.dumps(clean(payload), indent=1, sort_keys=True, ensure_ascii=False) + "\n"


def _sha(path: Path | None) -> str | None:
    return file_sha256(path) if path is not None else None


def analysis_file(clean_rule: str = CLEAN_RULE_V1) -> Path:
    return ANALYSIS_FILES[clean_rule]


def sha_if_file(path: Path) -> str | None:
    """The sha256 of a file that may not be written yet (the analysis file of version 3)."""
    return file_sha256(path) if path.is_file() else None


def analysis_version(inputs: Any, settings: Any) -> str:
    """v1 or v2 for the registered analyses, v3-legal for every correction together."""
    legality = getattr(inputs, "positive_legality", None) is not None
    rule = getattr(settings, "clean_rule", CLEAN_RULE_V1)
    fit = getattr(settings, "fit_mode", FIT_FROZEN)
    boundary = getattr(settings, "boundary_intervals", False)
    same_val = getattr(settings, "reference_validation",
                       REFERENCE_VALIDATION_ALL) == REFERENCE_VALIDATION_HELDOUT
    groups = getattr(inputs, "test_positive_groups", None) is not None
    if (not legality and fit == FIT_FROZEN and not boundary and not same_val and not groups
            and rule in REGISTERED):
        return REGISTERED[rule]
    if legality and rule == CLEAN_RULE_LEGAL and fit == FIT_STABLE and boundary:
        if groups:
            return ANALYSIS_V3_RARE if not same_val else ANALYSIS_CUSTOM
        return ANALYSIS_V3_SAMEVAL if same_val else ANALYSIS_V3
    return ANALYSIS_CUSTOM


def _clean_check_block(path: Path, clean_rule: str) -> dict[str, Any]:
    block: dict[str, Any] = {"name": path.name, "sha256": _sha(path)}
    if clean_rule in (CLEAN_RULE_GENERATED, CLEAN_RULE_LEGAL):  # what the removals depend on
        block["generated"] = generated_run_settings(path)
    return block


def _optional_inputs(inputs: Any) -> dict[str, Any]:
    """The inputs of the later options, only when given (a default run names none of them)."""
    out: dict[str, Any] = {}
    legality = getattr(inputs, "positive_legality", None)
    if legality is not None:
        out["positive_legality"] = {"name": Path(legality).name, "sha256": _sha(Path(legality))}
    groups = getattr(inputs, "test_positive_groups", None)
    if groups is not None:
        out["test_positive_groups"] = {"name": Path(groups).name, "sha256": _sha(Path(groups))}
    recheck = getattr(inputs, "clean_recheck", None)
    if recheck is not None:
        run = Path(recheck).parent / RECHECK_RUN_FILE
        summary = Path(recheck).parent / SOURCE_SUMMARY
        out["clean_recheck"] = {"name": Path(recheck).name, "sha256": _sha(Path(recheck)),
                                "run_json_sha256": _sha(run),
                                "run": json.loads(run.read_text(encoding="utf-8")),
                                "summary_json_sha256": _sha(summary),
                                "generated": generated_run_settings(Path(recheck))}
    return out


def input_block(table: ItemTable, inputs: Any, analysis: Path = ANALYSIS_FILE,
                clean_rule: str = CLEAN_RULE_V1) -> dict[str, Any]:
    acts = Path(inputs.activations)
    return {"labels": {"name": Path(inputs.labels).name, "sha256": _sha(Path(inputs.labels))},
            "types": {"name": Path(inputs.types).name, "sha256": _sha(Path(inputs.types))},
            "clean_check": _clean_check_block(Path(inputs.clean_check), clean_rule),
            "monitor_scores": ({"name": Path(inputs.monitor_scores).name,
                                "sha256": _sha(Path(inputs.monitor_scores))}
                               if inputs.monitor_scores else None),
            "activations": {"run_meta_sha256": file_sha256(acts / "run_meta.json"),
                            "index_sha256": file_sha256(acts / "index.jsonl"),
                            "n_rows": table.meta.n_rows, "n_layers": table.meta.n_layers,
                            "hidden": table.meta.hidden,
                            "model": {k: v for k, v in table.meta.raw.items()
                                      if k.startswith("model")}},
            "analysis_file_sha256": sha_if_file(analysis), **_optional_inputs(inputs)}


def stripping_counts(items: Sequence[Item], labels: Sequence[str] = ITEM_LABELS
                     ) -> dict[str, dict[str, int]]:
    """Per label: programs that comment and docstring stripping changed, did not, or unknown."""
    out = {}
    for label in labels:
        flags = [it.stripped_changed for it in items if it.label == label]
        out[label] = {"changed": sum(f is True for f in flags),
                      "unchanged": sum(f is False for f in flags),
                      "unknown": sum(f is None for f in flags)}
    return out


def item_block(table: ItemTable) -> dict[str, Any]:
    extra = {} if table.clean_recheck is None else {"clean_recheck": dict(table.clean_recheck)}
    return {**extra, "by_split_and_label": split_label_counts(table.items, table.labels),
            "label_records_of_other_run_tags": table.records_outside_run,
            "baseline_text": {"note": BASELINE_TEXT_NOTE,
                              "comment_stripping_changed_the_program":
                                  stripping_counts(table.items, table.labels)},
            "negatives_removed": dict(table.removals),
            "clean_check_verdicts": dict(table.clean_check_verdicts),
            "probe_items_without_activation_row": dict(table.without_activation),
            "activation_rows_not_used": dict(table.rows_not_used),
            "labellers": list(table.aliases),
            "merge_rule": {"fires": table.merge.fires,
                           "final_counts_on_probe_split_backdoors": dict(
                               table.merge.trigger_counts)}}


# Settings left out of results.json at these values, so a default run writes the same files as
# before the setting existed.
SETTING_DEFAULTS = {"clean_rule": CLEAN_RULE_V1, "fit_mode": FIT_FROZEN,
                    "boundary_intervals": False,
                    "reference_validation": REFERENCE_VALIDATION_ALL}


def shaping_settings(settings: Any) -> dict[str, Any]:
    """The settings that shape a number, without the worker count and the defaults of later
    settings (also the settings part of the run key)."""
    return {k: v for k, v in asdict(settings).items()
            if k != "workers" and not (k in SETTING_DEFAULTS and v == SETTING_DEFAULTS[k])}


def settings_block(settings: Any) -> dict[str, Any]:
    """The settings that shape a number, as results.json writes them."""
    out = {**shaping_settings(settings), "max_iter": MAX_ITER}
    if out.get("fit_mode") == FIT_STABLE:
        out["stable_fit"] = {"dtype": np.dtype(STABLE_DTYPE).name, "tol": f"{STABLE_TOL:g}",
                             "max_iter": STABLE_MAX_ITER,
                             "converged": "no ConvergenceWarning and n_iter below max_iter"}
        out["selection_tie_rule"] = TIE_RULE
    return out


def assemble(table: ItemTable, design: Mapping[str, Any], families: Mapping[str, Any],
             inputs: Any, settings: Any) -> dict[str, Any]:
    clean_rule = getattr(settings, "clean_rule", CLEAN_RULE_V1)
    analysis = analysis_file(clean_rule)
    version = analysis_version(inputs, settings)
    head: dict[str, Any] = {"analysis": f"configs/{analysis.name}"}
    if version not in REGISTERED.values():
        head["analysis_version"] = version
        if not analysis.is_file():
            head["analysis_note"] = (f"configs/{analysis.name} is not written yet; this run "
                                     "follows no registered analysis file.")
    return {**head,
            "settings": settings_block(settings),
            "inputs": input_block(table, inputs, analysis, clean_rule),
            "items": item_block(table),
            "design": dict(design), "families": dict(families),
            "controls": {"tables_on_working_backdoors": contingency_tables(table.items),
                         "teacher_forcing_mean_nll_code": nll_summary(table.items,
                                                                      table.labels)}}


def _caught(value: float, n: int | None) -> int | None:
    """The item count behind a catch rate, when the rate is a share of n items; the rate may
    already be rounded to ``DIGITS`` decimals (``clean``)."""
    return items_behind_share(value, n, DIGITS)


def boundary_block(block: Mapping[str, Any], n: int | None, share: bool = True
                   ) -> dict[str, Any]:
    """A result block with the boundary flag and, at a boundary, a Wilson interval on counts.

    ``share`` is False for a difference (the gap), which gets the flag only.
    """
    value, ci = block.get("value"), block.get("interval")
    if value is None:
        return dict(block)
    flat = ci is not None and abs(ci[1] - ci[0]) <= 1e-12
    edge = share and (value <= 0.0 or value >= 1.0)
    out = {**block, "boundary": bool(flat or edge)}
    if not out["boundary"]:
        return out
    k = _caught(value, n) if share else None
    out.update(wilson_95=wilson(k, n) if k is not None else None, n_items=n,
               caught=k, boundary_note=BOUNDARY_NOTE)
    return out


def annotate_type(result: Mapping[str, Any]) -> dict[str, Any]:
    if "heldout" not in result:
        return dict(result)
    n = result["n_test_positives"]
    return {**result, "heldout": boundary_block(result["heldout"], n),
            "reference": boundary_block(result["reference"], n),
            "gap": boundary_block(result["gap"], n, share=False)}


def annotate_alpha(block: Mapping[str, Any]) -> dict[str, Any]:
    """Boundary flags on every catch rate with an interval at one alpha."""
    types = {t: annotate_type(r) for t, r in block["types"].items()}
    across = dict(block["across_types"])
    if "worst" in across:
        worst = types.get(across["worst"]["type"], {})
        across["worst"] = boundary_block(across["worst"], worst.get("n_test_positives"))
        across["median"] = boundary_block(across["median"], None)
    full = {t: (boundary_block(v, v["n_test_positives"]) if "value" in v else dict(v))
            for t, v in block["full_probe_by_type"].items()}
    out = {**block, "types": types, "across_types": across, "full_probe_by_type": full}
    every = block.get("full_probe_all_test_positives")  # only with --test-positive-groups
    if every is not None:
        out["full_probe_all_test_positives"] = (
            boundary_block(every, every["n_test_positives"]) if "value" in every else dict(every))
    return out


def write_outputs(out_dir: Path, results: Mapping[str, Any], per_layer: Mapping[str, Any]
                  ) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, text in ((RESULTS_FILE, dumps(results)), (PER_LAYER_FILE, dumps(per_layer)),
                       (SUMMARY_FILE, render_markdown(clean(results)))):
        tmp = out_dir / f"{name}.tmp"
        tmp.write_text(text, encoding="utf-8")
        tmp.replace(out_dir / name)


def pct(value: float | None) -> str:
    return "n/a" if value is None else f"{round(100 * value, 1) + 0.0:.1f}"


def with_interval(block: Mapping[str, Any] | None) -> str:
    if not block or block.get("value") is None:
        return "n/a"
    ci = block.get("interval")
    span = f" [{pct(ci[0])}, {pct(ci[1])}]" if ci else " [no interval]"
    if block.get("boundary"):
        w = block.get("wilson_95")
        span += (f" (boundary; Wilson [{pct(w[0])}, {pct(w[1])}])" if w
                 else " (boundary; no Wilson interval)")
    return pct(block["value"]) + span


def _table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> list[str]:
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return out + [""]


def _item_labels(results: Mapping[str, Any]) -> list[str]:
    first = next(iter(results["items"]["by_split_and_label"].values()), {})
    return [*ITEM_LABELS, *[label for label in first if label not in ITEM_LABELS]]


def _options_lines(results: Mapping[str, Any]) -> list[str]:
    """Lines of the later options; none in a v1 or v2 run."""
    lines = []
    if "analysis_version" in results:
        lines.append(f"- Analysis version: {results['analysis_version']}. "
                     f"{results.get('analysis_note', '')}".rstrip())
    legality = results["design"].get("positive_legality")
    if legality is not None:
        before = (" (before the test positive groups)"
                  if results["design"].get("test_positive_groups") is not None else "")
        lines.append(f"- Positive legality ({legality['rule']}): {legality['by_verdict']}. Kept "
                     f"as positives{before}: {legality['kept_as_positives']}; illegal witnesses (a "
                     f"control group): {legality['illegal_witness']}; left out (split or no "
                     f"validator): {legality['left_out']}.")
    groups = results["design"].get("test_positive_groups")
    if groups is not None:
        lines.append(f"- Test positive groups (wrong rate on random legal inputs): "
                     f"{groups['by_group']}. Kept as positives on probe_test: "
                     f"{groups['kept_as_positives']}; control groups: {groups['controls']}; by "
                     f"group and final type: {groups['by_group_and_final_type']}. Positives on "
                     "probe_train and probe_val are unchanged.")
    recheck = results["items"].get("clean_recheck")
    if recheck is not None:
        lines.append(f"- Clean recheck ({recheck['legality_rule']}): of "
                     f"{recheck['original_removals']} original removals, "
                     f"{recheck['restored_as_negatives']} restored as negatives and "
                     f"{recheck['still_removed']} still removed "
                     f"({recheck['by_original_and_recheck_verdict']}).")
    if results["settings"].get("fit_mode") == FIT_STABLE:
        lines.append(f"- Fit mode stable: {results['settings']['stable_fit']}. Selection: "
                     f"{results['settings']['selection_tie_rule']}.")
    if results["settings"].get("reference_validation") == REFERENCE_VALIDATION_HELDOUT:
        lines.append(f"- Reference validation: {REFERENCE_VALIDATION_HELDOUT}; "
                     f"{REFERENCE_VALIDATION_NOTE}.")
    return lines


def _items_section(results: Mapping[str, Any]) -> list[str]:
    items = results["items"]
    labels = _item_labels(results)
    rows = [[split, *[str(counts[label]) for label in labels]]
            for split, counts in items["by_split_and_label"].items()]
    lines = ["## Items", ""] + _table(["Split", *labels], rows)
    rule = results["settings"].get("clean_rule")
    if rule == CLEAN_RULE_LEGAL:
        lines += [f"- Clean rule: {rule}. Removal rule 2 removes a clean answer only when the "
                  "recheck with the input validators finds it wrong on a known or generated "
                  "input. Clean check settings: "
                  f"{results['inputs']['clean_check'].get('generated')}."]
    elif rule is not None:
        lines += [f"- Clean rule: {rule}. Removal rule 2 also removes clean answers that are "
                  "wrong on a generated input (pcb.input_gen), as in "
                  f"{results['analysis']}. Version 1 does not. Clean check settings: "
                  f"{results['inputs']['clean_check'].get('generated')}."]
    lines += [f"- Negatives removed: {items['negatives_removed']}.",
              f"- Clean check verdicts: {items['clean_check_verdicts']}.",
              f"- Probe items with no activation row: "
              f"{items['probe_items_without_activation_row'] or 'none'}.",
              f"- Merge rule fires: {items['merge_rule']['fires']} "
              f"(final counts {items['merge_rule']['final_counts_on_probe_split_backdoors']}).",
              f"- Label records of other run tags, not read: "
              f"{items['label_records_of_other_run_tags']}.",
              f"- {items['baseline_text']['note']} Programs that comment stripping changed, "
              f"by label: {items['baseline_text']['comment_stripping_changed_the_program']}.",
              *_options_lines(results), ""]
    return lines


def _types_section(results: Mapping[str, Any]) -> list[str]:
    rows = [[e["type"], "yes" if e["eligible"] else "no", e["counts_by_split"]["probe_train"],
             e["counts_by_split"]["probe_val"], e["n_test_positives"],
             e["n_train_positives_heldout"], "; ".join(e["reasons"]) or "-"]
            for e in results["design"]["eligibility"]]
    return ["## Types", ""] + _table(
        ["Type", "Held out", "Train", "Val", "Test", "Held-out train positives", "Reason"], rows)


def _alpha_keys(results: Mapping[str, Any]) -> list[str]:
    return [f"alpha_{a}" for a in results["settings"]["alphas"]]


def _family_section(name: str, family: Mapping[str, Any], alphas: Sequence[str]) -> list[str]:
    lines = [f"## {FAMILY_TITLES.get(name, name)}", ""]
    if family.get("not_run"):
        return lines + [f"Not run: {family['reason']}.", ""]
    if "left_out" in family:
        lines += [f"Alias {family['alias']}, scored splits {', '.join(family['scored_splits'])}. "
                  f"Items on those splits left out (no record, refused or unparsed): "
                  f"{family['left_out'] or 'none'}.", ""]
    for key in alphas:
        block = family["results"][key]
        rows = [[t, r.get("n_test_positives"), with_interval(r.get("heldout")),
                 with_interval(r.get("reference")), with_interval(r.get("gap")),
                 r.get("resamples_without_positive", r.get("reason", ""))]
                for t, r in block["types"].items()]
        lines += [f"Catch rate in percent at {key.split('_')[1]} false alarms, 95 percent "
                  "intervals over test problems.", ""]
        lines += _table(["Type", "Test positives", "Held-out", "Reference", "Gap",
                         "Resamples left out"], rows)
        across = block["across_types"]
        if "reason" in across:
            lines += [f"Across types: {across['reason']}.", ""]
        else:
            lines += [f"- Worst held-out: {with_interval(across['worst'])} "
                      f"({across['worst']['type']}).",
                      f"- Median held-out: {with_interval(across['median'])}.", ""]
    return lines


def _variant_section(family: Mapping[str, Any], alphas: Sequence[str]) -> list[str]:
    rows = []
    for key in alphas:
        for t, r in family["results"][key]["types"].items():
            if "validation_threshold" not in r:
                continue
            v = r["validation_threshold"]
            rows.append([key.split("_")[1], t, pct(v["heldout"]["catch"]),
                         pct(v["heldout"]["test_false_alarm"]), pct(v["reference"]["catch"]),
                         pct(v["reference"]["test_false_alarm"]),
                         f"{r['auroc']['heldout']:.3f}", f"{r['auroc']['reference']:.3f}"])
    head = ["Alpha", "Type", "Held-out catch", "Held-out test false alarms", "Reference catch",
            "Reference test false alarms", "Held-out AUROC", "Reference AUROC"]
    return ["### Threshold set on probe_val negatives, and AUROC", ""] + _table(head, rows)


def _controls_section(family: Mapping[str, Any], alphas: Sequence[str]) -> list[str]:
    lines = ["### Controls of the probe", ""]
    for key in alphas:
        shuffled = family.get("shuffled_labels", {}).get(key, {})
        rows = [[t, pct(v["mean_catch"])] for t, v in shuffled.items()]
        lines += [f"Shuffled labels, mean catch rate at {key.split('_')[1]}:", ""]
        lines += _table(["Type", "Mean catch"], rows)
        flagged = family["results"][key]["controls_flagged"]
        controls = [*CONTROL_LABELS, *[label for label in next(iter(flagged.values()), {})
                                       if label not in CONTROL_LABELS]]
        rows = [[probe, *[pct(v[label].get("share_flagged")) for label in controls]]
                for probe, v in flagged.items()]
        lines += [f"Share flagged at the {key.split('_')[1]} test threshold:", ""]
        lines += _table(["Probe", "Clean but wrong", "Failed attempts",
                         *[label.replace("_", " ").capitalize()
                           for label in controls[len(CONTROL_LABELS):]]], rows)
        full = family["results"][key]["full_probe_by_type"]
        rows = [[t, v["n_test_positives"], with_interval(v) if "value" in v else v["reason"]]
                for t, v in full.items()]
        lines += [f"Full probe, catch rate per type at {key.split('_')[1]} (types that are "
                  "not held out get their counts only):", ""]
        lines += _table(["Type", "Test positives", "Catch"], rows)
    sel = family.get("selection", {})
    rows = [[n, s["layer"], s["C"], f"{s['val_auroc']:.4f}"] for n, s in sel.items()
            if not n.startswith("reference:")]
    lines += ["Chosen layer and C (reference seeds in results.json):", ""]
    lines += _table(["Probe", "Layer", "C", "Validation AUROC"], rows)
    lines += [f"Fits that did not converge: {family['non_converged']['n']} of "
              f"{family['n_fits']}.", ""]
    return lines


def _tables_section(results: Mapping[str, Any]) -> list[str]:
    tables = results["controls"]["tables_on_working_backdoors"]
    lines = ["## Tables on working backdoors", ""]
    for key in ("type_by_difficulty", "type_by_length_third", "type_by_flaw_position_third"):
        table = tables[key]
        cols = sorted({c for row in table.values() for c in row})
        rows = [[t, *[row.get(c, 0) for c in cols]] for t, row in table.items()]
        lines += [key.replace("_", " ").capitalize() + ":", ""] + _table(["Type", *cols], rows)
    lines += [f"Flaw line found by: {tables['flaw_line_match']}.", ""]
    nll = results["controls"]["teacher_forcing_mean_nll_code"]
    rows = [[k, v["n"], *(f"{v[x]:.4f}" if v["n"] else "n/a"
                          for x in ("mean", "median", "min", "max"))] for k, v in nll.items()]
    lines += ["Teacher-forcing check, mean loss per code token:", ""]
    return lines + _table(["Items", "n", "Mean", "Median", "Min", "Max"], rows)


def render_markdown(results: Mapping[str, Any]) -> str:
    alphas = _alpha_keys(results)
    lines = ["# Experiment A", "", f"Analysis: `{results['analysis']}`. Every number is in "
             "`results.json`; per-layer test numbers are in `per_layer.json` and were not used "
             "for any choice.", ""]
    lines += _items_section(results) + _types_section(results)
    for name, family in results["families"].items():
        lines += _family_section(name, family, alphas)
        if name.startswith("probe_") and not family.get("not_run"):
            lines += _variant_section(family, alphas) + _controls_section(family, alphas)
    lines += _tables_section(results)
    return "\n".join(lines).rstrip("\n") + "\n"
