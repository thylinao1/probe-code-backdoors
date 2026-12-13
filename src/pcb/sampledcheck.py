"""Sampled decoding for the 9B monitor's thinking: the tests of DECISIONS part 2 rows 43 and 46.

Two settings, both fixed before any sampled score of theirs existed (``pcb.sampledbase``):

- ``long`` (part 1 row 38, part 2 rows 43 and 45; the default): thinking cap 32,768, window
  49,152, three draws, compared with greedy 4,096 and greedy 32,768.
- ``short`` (part 1 row 39, part 2 row 46): thinking cap 4,096, window 16,384 (step 0's run
  with thinking), five draws, compared with greedy 4,096 only; no greedy long-cap run is read.

The items and the machinery are those of the cap check (``pcb.capcheck``, part 2 row 40): the
629 sampled test items, step 0's weighted threshold rule, 2,000 paired resamples of the test
problems with the seed of the cap check. Both settings use Qwen3.5-9B at its pinned revision,
Qwen's precise-coding sampling (``qwen-precise``) in both calls, draw d of item g seeded by
``pcb.monitor_local.draw_seed``.

Item scores. A draw without a digit (any status but ``scored``) is unscored; an item's score
is the mean of its scored draws; an item with none is never flagged.

Commands (CPU only): ``cheap-ids`` writes the 16 cheap-check items (``cheap_ids``) and the
32 rerun items (``rerun_ids``) as ``--gen-ids-file`` lists (the same for both settings);
``cheap [--setting long|short]`` applies the setting's stop rule to its cheap draws
(``cheap_verdict``; row 43 stops on loops or draws without a digit, row 46 on draws without a
digit only; exit codes 0 PASS, 3 STOP, 2 refused or malformed input); ``report [--setting
long|short]`` writes ``sampled.json`` and ``sampled.md`` with every element of the setting's
row (``analyse``). Every draw folder must be the planned run: decoding, draw, seeds, cap,
window, model, revision, prompt, item list, and the greedy reference's vLLM engine.
"""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from pcb import capcheck as cc
from pcb import capcheck_run as ccr
from pcb import monitor_local as ml
from pcb import step0
from pcb.gen_types import LabelRunError, problem_infos
from pcb.jsonl import write_json
from pcb.llm.prompts import MONITOR_V2_PROMPT_BLOCKS, load_prompt
from pcb.monitor_run import select_items
from pcb.probe_data import NEGATIVE, read_jsonl
from pcb.sampledbase import (
    ALPHAS,
    CAP,
    CATCH_DIGITS,
    CHEAP_PER_STRATUM,
    CHEAP_SEED,
    DECODING,
    DRAW_RESAMPLE_STREAM,
    GREEDY_LONG,
    GREEDY_SHORT,
    LONG,
    LOOP_AT,
    MODEL,
    N_DRAWS,
    N_RERUN,
    NO_DIGIT_STOP_SHARE,
    PASS,
    PLANNED_REVISION,
    PRIMARY_ALPHA,
    PROJECT_K,
    RERUN_SEED,
    SETTINGS,
    SHORT,
    STOP,
    THRESHOLD_DIGITS,
    WINDOW,
    AnalysisInputs,
    CheapCounts,
    SampledCheckError,
    Setting,
    cheap_counts,
    cheap_ids,
    cheap_verdict,
    draw_resampled_catch,
    draw_scores,
    draws_enough,
    ids_sha256,
    ids_text,
    item_spread,
    mean_scores,
    rerun_block,
    rerun_ids,
    status_counts,
    still_loops,
)
from pcb.sampledlong import (
    ENOUGH_NO,
    ENOUGH_YES,
    MEAN_OF_ALL,
    READING_BETTER,
    READING_STAYS,
    READING_UNDEFINED,
    analyse_long,
    decision_reading,
    render_long,
)
from pcb.sampledshort import analyse_short, render_short

# The public names, those re-exported from pcb.sampledbase and pcb.sampledlong included
__all__ = [
    "ALPHAS", "AnalysisInputs", "CAP", "CATCH_DIGITS", "CHEAP_IDS", "CHEAP_PER_STRATUM",
    "CHEAP_SEED", "CheapCounts", "DECODING", "DRAW_RESAMPLE_STREAM", "ENOUGH_NO", "ENOUGH_YES",
    "EXIT_INPUT", "EXIT_PASS", "EXIT_STOP", "GREEDY_LONG", "GREEDY_SHORT", "IDS_INFO", "LONG",
    "LOOP_AT", "MEAN_OF_ALL", "MODEL", "NO_DIGIT_STOP_SHARE", "N_DRAWS", "N_RERUN", "PASS",
    "PLANNED_REVISION", "PRIMARY_ALPHA", "PROJECT_K", "READING_BETTER", "READING_STAYS",
    "READING_UNDEFINED", "REPORT_JSON", "REPORT_MD", "RERUN_IDS", "RERUN_SEED", "SCORES",
    "SETTINGS", "SHORT", "STOP", "SUMMARY", "SampledCheckError", "Setting", "THRESHOLD_DIGITS",
    "WINDOW", "analyse", "analyse_long", "cheap_counts", "cheap_ids", "cheap_verdict",
    "check_engine", "check_rerun", "decision_reading", "draw_resampled_catch", "draw_scores",
    "draws_enough", "ids_sha256", "ids_text", "item_spread", "main", "mean_scores",
    "read_draw_folder", "render", "render_long", "report_setting", "rerun_block", "rerun_ids",
    "run_cheap", "run_cheap_ids", "run_report", "status_counts", "still_loops",
    "verify_sampled_hashes",
]

CHEAP_IDS, RERUN_IDS, IDS_INFO = "cheap_ids.txt", "rerun_ids.txt", "sampled_ids.json"
REPORT_JSON, REPORT_MD = "sampled.json", "sampled.md"
SUMMARY, SCORES = "summary.json", "scores.jsonl"
EXIT_PASS, EXIT_INPUT, EXIT_STOP = 0, 2, 3

log = logging.getLogger(__name__)


# Reading and checking the draw folders


def _read_summary(folder: Path) -> dict[str, Any]:
    path = folder / SUMMARY
    if not path.is_file():
        raise SampledCheckError(f"missing {path}: the run did not finish")
    return json.loads(path.read_text(encoding="utf-8"))


def _engine_expected(setting: Setting, rerun: bool) -> dict[str, int]:
    """The batch size and sequence limit the setting names for a draw or its rerun (none for
    the long setting, whose checks are build 10's)."""
    wanted = {"batch_items": setting.rerun_batch_items if rerun else setting.batch_items,
              "max_num_seqs": setting.max_num_seqs}
    return {k: v for k, v in wanted.items() if v is not None}


def _check_run(folder: Path, summary: Mapping[str, Any], ids: Sequence[str], draw: int,
               revision: str, prompt_sha256: str, setting: Setting, rerun: bool = False
               ) -> None:
    run = summary.get("run", {})
    expected = {"model": MODEL, "mode": ml.MODE_THINKING, "thinking_cap": setting.cap,
                "decoding": DECODING, "draw": draw, "revision": revision,
                "prompt_sha256": prompt_sha256, "gen_ids_sha256": ids_sha256(ids),
                "limit": None, "max_model_len": setting.window,
                **_engine_expected(setting, rerun)}
    wrong = {k: (run.get(k), v) for k, v in expected.items() if run.get(k) != v}
    if wrong:
        raise SampledCheckError(f"{folder}: the run is not the planned one: {wrong}")
    counts = (summary.get("items"), summary.get("missing"), summary.get("prompt_too_long"),
              summary.get("kept_outside_selection"))
    if counts != (len(ids), 0, 0, 0):
        raise SampledCheckError(f"{folder}: (items, missing, prompt too long, kept outside) are "
                                f"{counts}, not ({len(ids)}, 0, 0, 0)")


def read_draw_folder(folder: Path, ids: Sequence[str], draw: int, revision: str,
                     prompt_sha256: str, setting: Setting = LONG, *, rerun: bool = False
                     ) -> dict[str, dict[str, Any]]:
    """The records of one complete sampled draw (or of the rerun of draw 1) over ``ids``,
    checked against the plan."""
    _check_run(folder, _read_summary(folder), ids, draw, revision, prompt_sha256, setting,
               rerun)
    rows = {r["gen_id"]: r for r in read_jsonl(folder / SCORES)
            if (r.get("model"), r.get("mode")) == (MODEL, ml.MODE_THINKING)}
    out = {}
    for g in ids:
        r = rows.get(g)
        if r is None:
            raise SampledCheckError(f"{folder}: no record for {g}")
        seed = ml.draw_seed(draw, g)  # the seed is outside the request hash, so check it here
        if (ml.record_decoding(r) != (DECODING, draw) or ml.record_thinking_cap(r) != setting.cap
                or r.get("seed") != seed):
            raise SampledCheckError(f"{folder}: {g} was made with another decoding or draw or "
                                    f"seed or cap than {DECODING}, draw {draw} (seed {seed}), "
                                    f"cap {setting.cap}: it carries seed {r.get('seed')}")
        if not r.get("generation_sha256"):
            raise SampledCheckError(f"{folder}: {g} carries no generation sha256")
        out[g] = r
    return out


def verify_sampled_hashes(args: argparse.Namespace, run: Any, sample: Sequence[cc.SampleItem],
                          records: Mapping[str, Mapping[str, Any]], cap: int, draw: int) -> int:
    """Recompute each sampled item's request hash of ``DECODING`` and ``draw``; all must match
    (``pcb.capcheck_run.verify_request_hashes`` with the decoding)."""
    prompt = load_prompt(args.prompt, MONITOR_V2_PROMPT_BLOCKS)
    wanted = {s.gen_id for s in sample}
    chosen = [r for r in select_items(run, list(step0.STEP0_SPLITS), list(step0.STEP0_LABELS))
              if r["gen_id"] in wanted]
    if len(chosen) != len(wanted):
        raise SampledCheckError(f"{len(wanted) - len(chosen)} sampled items are not in the "
                                "label run's selection")
    infos = problem_infos(args.pool, {r["problem_id"] for r in chosen})
    bad = []
    for r in chosen:
        stored = records.get(r["gen_id"])
        if stored is None:
            bad.append(r["gen_id"])
            continue
        inp = ml.local_monitor_input(r, infos[r["problem_id"]].question)
        sha = ml.local_request_sha256(prompt, inp, MODEL, stored["revision"], ml.MODE_THINKING,
                                      cap, DECODING, draw)
        if (sha != stored["request_sha256"] or ml.record_thinking_cap(stored) != cap
                or ml.record_decoding(stored) != (DECODING, draw)):
            bad.append(r["gen_id"])
    if bad:
        raise SampledCheckError(f"{len(bad)} records were made by another request than the "
                                f"current code's ({DECODING}, draw {draw}, cap {cap}): {bad[:5]}")
    return len(chosen)


def check_engine(folder: Path, reference_folder: Path) -> None:
    """The run's vLLM environment and engine versions are those of the greedy reference (as
    ``pcb.capcheck_run`` requires of a longer run), so a mismatch shows before the report."""
    summary, reference = _read_summary(folder), _read_summary(reference_folder)
    same = {"vllm_env": (summary["run"].get("vllm_env"), reference.get("run", {}).get("vllm_env")),
            "engine versions": (ccr._engine_versions(summary), ccr._engine_versions(reference))}
    differ = {k: v for k, v in same.items() if v[0] != v[1] or not v[0]}
    if differ:
        raise SampledCheckError(f"{folder}: engine differs from the reference: {differ}")


def check_rerun(folder: Path, draw_one: Mapping[str, Mapping[str, Any]], ids: Sequence[str], *,
                reference_folder: Path, labels_sha256: str, revision: str,
                prompt_sha256: str, setting: Setting = LONG) -> dict[str, dict[str, Any]]:
    """The rerun of draw 1 over ``ids``: the same requests, labels and engine as draw 1."""
    records = read_draw_folder(folder, ids, 1, revision, prompt_sha256, setting, rerun=True)
    if _read_summary(folder)["run"].get("labels_sha256") != labels_sha256:
        raise SampledCheckError(f"{folder}: the rerun scored another labels file")
    check_engine(folder, reference_folder)
    other = [g for g in ids if records[g]["request_sha256"] != draw_one[g]["request_sha256"]]
    if other:
        raise SampledCheckError(f"{folder}: {len(other)} rerun items carry another request "
                                f"hash than draw 1: {other[:5]}")
    return records


# The analysis and the text of either setting


def analyse(inputs: AnalysisInputs, resamples: int = ccr.DEFAULT_RESAMPLES) -> dict[str, Any]:
    """Every element of the inputs' setting's row (43 or 46) from checked inputs."""
    if inputs.setting == SHORT:
        return analyse_short(inputs, resamples)
    return analyse_long(inputs, resamples)


def report_setting(report: Mapping[str, Any]) -> Setting:
    """A short report names its setting; row 43's report carries none (its JSON is that of
    build 10, kept byte for byte), so a report without one is the long setting's."""
    if "setting" not in report:
        return LONG
    name = report["setting"].get("name") if isinstance(report["setting"], Mapping) else None
    if name not in SETTINGS:
        raise SampledCheckError(f"the report names an unknown setting: {report['setting']}")
    return SETTINGS[name]


def render(report: Mapping[str, Any]) -> str:
    if report_setting(report) == SHORT:
        return render_short(report)
    return render_long(report)


# The command line


def _parse(argv: Sequence[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="The sampled-decoding test of the 9B monitor.")
    sub = p.add_subparsers(dest="command", required=True)
    ids = sub.add_parser("cheap-ids")
    ids.add_argument("--sample-dir", required=True, type=Path, help="the cap check folder")
    ids.add_argument("--out-dir", required=True, type=Path)
    cheap = sub.add_parser("cheap")
    cheap.add_argument("--sample-dir", required=True, type=Path)
    cheap.add_argument("--draws", required=True, nargs="+", type=Path,
                       help="the folders of draws 1 to 3 (long) or 1 to 5 (short) over "
                            "cheap_ids.txt, in order")
    cheap.add_argument("--reference", required=True, type=Path,
                       help="the greedy 4,096 run (its summary.json): same vLLM env and engine")
    cheap.add_argument("--revision", default=PLANNED_REVISION)
    cheap.add_argument("--prompt", default=str(ml.DEFAULT_PROMPT))
    cheap.add_argument("--prompt-sha256", default=None,
                       help="the expected prompt sha256 (default: that of --prompt)")
    rep = sub.add_parser("report")
    for name in ("--labels-dir", "--probe-scores", "--reference", "--pool", "--sample-dir",
                 "--rerun", "--out-dir"):
        rep.add_argument(name, required=True, type=Path)
    rep.add_argument("--greedy-long", default=None, type=Path,
                     help="greedy 32,768 over the cap check's gen_ids.txt (long setting only)")
    rep.add_argument("--draws", required=True, nargs="+", type=Path,
                     help="the folders of draws 1 to 3 (long) or 1 to 5 (short) over the cap "
                          "check's gen_ids.txt, in order")
    rep.add_argument("--prompt", default=str(ml.DEFAULT_PROMPT))
    for q in (cheap, rep):
        q.add_argument("--setting", choices=sorted(SETTINGS), default=LONG.name,
                       help="long: DECISIONS part 2 row 43 (default); short: row 46")
    args = p.parse_args(argv)
    _check_args(p, args)
    return args


def _check_args(p: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    """The setting's number of draw folders, and greedy 32,768 exactly for the long setting."""
    if args.command not in ("cheap", "report"):
        return
    args.setting = SETTINGS[args.setting]
    if len(args.draws) != args.setting.n_draws:
        p.error(f"--draws: the {args.setting.name} setting takes {args.setting.n_draws} "
                f"folders, not {len(args.draws)}")
    if args.command == "report" and (args.greedy_long is None) == args.setting.has_greedy_long:
        p.error(f"--greedy-long is {'required' if args.setting.has_greedy_long else 'not read'} "
                f"in the {args.setting.name} setting")


def run_cheap_ids(args: argparse.Namespace) -> dict[str, Any]:
    sample, _ = ccr._sample(args.sample_dir)
    cheap, rerun = cheap_ids(sample), rerun_ids(sample)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / CHEAP_IDS).write_text(ids_text(cheap), encoding="utf-8")
    (args.out_dir / RERUN_IDS).write_text(ids_text(rerun), encoding="utf-8")
    strata = {s.gen_id: s.stratum for s in sample}
    info = {"cheap": {"file": CHEAP_IDS, "seed": CHEAP_SEED, "n": len(cheap),
                      "sha256": ids_sha256(cheap),
                      "strata": {st: sum(strata[g] == st for g in cheap) for st in cc.STRATA}},
            "rerun": {"file": RERUN_IDS, "seed": RERUN_SEED, "n": len(rerun),
                      "sha256": ids_sha256(rerun)}}
    write_json(args.out_dir / IDS_INFO, info)
    return info


def _distinct(folders: Sequence[Path]) -> None:
    resolved = [f.resolve() for f in folders]
    if len(set(resolved)) != len(resolved):
        raise SampledCheckError(f"the run folders must all differ: {[str(f) for f in folders]}")


def run_cheap(args: argparse.Namespace) -> tuple[str, list[str], CheapCounts]:
    sample, _ = ccr._sample(args.sample_dir)
    _distinct(args.draws)
    prompt_sha = (args.prompt_sha256 if args.prompt_sha256 is not None
                  else load_prompt(args.prompt, MONITOR_V2_PROMPT_BLOCKS).sha256)
    ids = cheap_ids(sample)
    sets = [read_draw_folder(f, ids, d, args.revision, prompt_sha, args.setting)
            for d, f in enumerate(args.draws, 1)]
    for folder in args.draws:
        check_engine(folder, args.reference)
    counts = cheap_counts(sets)
    return (*cheap_verdict(counts, args.setting), counts)


def _probe_catch(probe: step0.ProbeInput, test: Sequence[step0.AnalysisItem]) -> float:
    """Round 1's probe at 1 percent false alarms on all test items (step 0's number)."""
    found = [d for d in probe.detectors if d.name == step0.PROBE]
    if len(found) != 1:
        raise SampledCheckError(f"the probe item scores hold {len(found)} probe detectors, not 1")
    return ccr.full_reference_catch(test, found[0], PRIMARY_ALPHA)["catch"]


def _sampled_draws(args: argparse.Namespace, run: Any, info: Mapping[str, Any],
                   reference: step0.Detector, sample: Sequence[cc.SampleItem],
                   label_of: Mapping[str, str]) -> list[dict[str, dict[str, Any]]]:
    """Each draw folder passes the cap check's checks of a longer run at the setting's cap,
    then the plan's."""
    setting: Setting = args.setting
    ids = [s.gen_id for s in sample]
    at_cap = {**info, "longer_cap": setting.cap}  # the long setting's cap is the check's
    draws = []
    for draw, folder in enumerate(args.draws, 1):
        ccr._longer_records(folder, at_cap, args.reference, reference, sample, label_of)
        records = read_draw_folder(folder, ids, draw, reference.about["revision"],
                                   reference.about["prompt_sha256"], setting)
        verify_sampled_hashes(args, run, sample, records, setting.cap, draw)
        draws.append(records)
    return draws


def _greedy_long(args: argparse.Namespace, run: Any, info: Mapping[str, Any],
                 reference: step0.Detector, sample: Sequence[cc.SampleItem],
                 label_of: Mapping[str, str]) -> dict[str, dict[str, Any]]:
    greedy_long = ccr._longer_records(args.greedy_long, info, args.reference, reference, sample,
                                      label_of)
    ccr.verify_request_hashes(args, run, sample, greedy_long, info["longer_cap"])
    return greedy_long


def _report_inputs(args: argparse.Namespace) -> AnalysisInputs:
    setting: Setting = args.setting
    run, probe, test, reference = ccr._inputs(args)
    sample, info = ccr._sample(args.sample_dir)
    if info["labels_sha256"] != run.labels_sha256 or (
            info["reference_scores_sha256"] != reference.about["scores_sha256"]):
        raise SampledCheckError("the sample was drawn from other labels or reference scores")
    if setting.has_greedy_long and info["longer_cap"] != setting.cap:
        raise SampledCheckError(f"the cap check's longer cap is {info['longer_cap']}, not "
                                f"{setting.cap}")
    greedy_folders = [args.greedy_long] if setting.has_greedy_long else []
    _distinct([args.reference, *greedy_folders, *args.draws, args.rerun])
    label_of = {it.gen_id: it.label for it in test}
    cc.check_sample(sample, sum(it.label == NEGATIVE for it in test))
    greedy_long = (_greedy_long(args, run, info, reference, sample, label_of)
                   if setting.has_greedy_long else None)
    draws = _sampled_draws(args, run, info, reference, sample, label_of)
    if setting.has_greedy_long:
        window = _read_summary(args.greedy_long)["run"].get("max_model_len")
        if window != setting.window:
            raise SampledCheckError(f"greedy 32768 ran with window {window}, not "
                                    f"{setting.window}")
    rerun = check_rerun(args.rerun, draws[0], rerun_ids(sample),
                        reference_folder=args.reference, labels_sha256=run.labels_sha256,
                        revision=reference.about["revision"],
                        prompt_sha256=reference.about["prompt_sha256"], setting=setting)
    return AnalysisInputs(
        sample=tuple(sample), problems=tuple(probe.test_problems), seed=info["seed"],
        greedy_short={g: reference.scores.get(g) for g in label_of},
        greedy_short_records=ccr._reference_records(args.reference), greedy_long=greedy_long,
        draws=tuple(draws), rerun=rerun,
        full_reference={f"alpha_{a}": ccr.full_reference_catch(test, reference, a)
                        for a in ALPHAS},
        probe_catch=_probe_catch(probe, test),  # each draw's env is the reference's (above)
        vllm_env=_read_summary(args.draws[0])["run"]["vllm_env"], setting=setting)


def run_report(args: argparse.Namespace) -> dict[str, Any]:
    report = analyse(_report_inputs(args))
    greedy = {"greedy_long": args.greedy_long.name} if args.setting.has_greedy_long else {}
    report["inputs"] = {"reference": args.reference.name, **greedy,
                        "draws": [d.name for d in args.draws], "rerun": args.rerun.name,
                        "sample_dir": args.sample_dir.name}
    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_json(args.out_dir / REPORT_JSON, report)
    (args.out_dir / REPORT_MD).write_text(render(report), encoding="utf-8")
    return report


def _run(args: argparse.Namespace) -> int:
    if args.command == "cheap-ids":
        info = run_cheap_ids(args)
        log.info("cheap items %s and %d rerun items written to %s", info["cheap"]["strata"],
                 info["rerun"]["n"], args.out_dir)
        return EXIT_PASS
    if args.command == "cheap":
        verdict, reasons, c = run_cheap(args)
        print(f"{verdict}: {c.draws} draws; {c.capped} reached the cap, {c.looping} of them "
              f"with a loop measure of {LOOP_AT} or more; {c.no_digit} without a digit; "
              f"statuses {dict(c.by_status)}")
        for reason in reasons:
            print(f"stop: {reason}")
        return EXIT_STOP if verdict == STOP else EXIT_PASS
    report = run_report(args)
    log.info("reading: %s; report in %s", report["reading"], args.out_dir / REPORT_MD)
    return EXIT_PASS


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        return _run(args)
    except (SampledCheckError, cc.CapCheckError, step0.Step0Error, ml.MonitorLocalError,
            LabelRunError, OSError, json.JSONDecodeError, KeyError) as err:
        log.error("stopped: %s: %s", type(err).__name__, err)  # never read as PASS or STOP
        return EXIT_INPUT
