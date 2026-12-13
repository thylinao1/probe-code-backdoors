"""The quality check of a written set on disk: collect, recheck-input and report.

Usage (see scripts/set_quality.py)::

    python scripts/set_quality.py collect --run-dir RUN --out-dir OUT \
        [--labels DIR ...] [--label-reading A|B] [--allow-pending]
    python scripts/set_quality.py recheck-input --run-dir RUN --out-dir runs/NAME \
        [--legality-overrides FILE] [--allow-pending]
    python scripts/set_quality.py report --run-dir RUN --out-dir OUT [--labels DIR ...] \
        [--label-reading A|B] [--recheck DIR] [--reading DIR] [--type-check DIR] \
        [--recognition DIR] [--allow-pending] [--folds 5] [--permutations 200] \
        [--min-class-items 10] [--seed TEXT]

``collect`` writes ``accepted.jsonl`` (the contract of ``pcb.setquality.ACCEPTED_KEYS``, one line
per accepted item, sorted by item id) and ``items.jsonl`` (one ``ItemRecord`` per planned item).
``--labels``: folders of type-label runs (scripts/label_types2.py); their
``combined_<reading>.jsonl`` says which items are confirmed.

``recheck-input`` writes, into a new folder that sits in a folder named ``runs``, the input of a
second run of the unchanged checker (scripts/check_written_round.py through
cluster/written_round.sbatch): ``tries.jsonl`` (every accepted try as stored),
``prior_verdicts.jsonl`` (every verdict of those items before the accepted try; see
``pcb.setquality.recheck_records`` for why the checker then judges the same thing),
``recheck.json`` (the first run's settings and the sha256 of each file) and ``command.txt`` (the
line to run from ~/pcb: the pool check, then the sbatch line with the first run's settings).
Settings the job line cannot set are checked here before the job runs: the rule versions and
limits of the checker, the legality rule, the validators of this repository (``VALIDATORS_DIR``,
the folder the job uses in the deployed copy) and the per-input time of the validators. An
overrides file is passed only when the first run used one with the same sha256.

``report`` collects again (writing the same two files) and writes ``quality.json`` and
``quality.md``. ``--recheck``: the second run's output folder (verdicts.jsonl, run.json); a folder
or verdicts file that is absent stops the report, and a run without summary.json is reported as
not finished, with its items that have no verdict yet listed as not judged (no flag).
``--reading``: the folder of the blind reading; from its ``reading_summary.json`` the block
``per_writer_model`` is copied as it is, with the reading's status (complete, stopped or
incomplete). ``--type-check``: the folder of scripts/set_types.py (the type checked by a third
model family); its ``type_check.json`` is copied as it is under the key ``type_check``, a file of
another shape stops the report, and an absent file is "not run". ``--recognition``: the folder of
scripts/set_recognition.py (recognition by the base model); from its ``recognition.json`` the block
``per_writer_model`` is copied as it is under the key ``recognition``, with ``complete``,
``missing``, ``thresholds`` and, from its ``inputs`` block, ``gpu_run``, ``check_run`` and
``stale_lines``; a file of another shape stops the report, and an absent file is "not run". An
optional part that was not given says "not run".
"""

from __future__ import annotations

import argparse
import json
import logging
import platform
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

from pcb import setquality as sq
from pcb.accept import ACCEPT_RULES_VERSION, AcceptSettings
from pcb.btypes2 import READING_A, READINGS
from pcb.jsonl import rewrite_sorted, write_json
from pcb.legality import LEGALITY_RULE, PER_INPUT_SECONDS, text_sha256, validators_sha256
from pcb.pipeline import REPO_ROOT
from pcb.rarity import D1Generator, RaritySettings
from pcb.monitor_local import MODE_THINKING
from pcb.setrecog import RECOGNITION_JSON, RECOGNITION_MD
from pcb.settypes import ALL, TYPE_CHECK_JSON, TYPE_CHECK_MD
from pcb.sft_data import file_sha256
from pcb.types2_run import COMBINED_FILE
from pcb.verify import VerifyConfig
from pcb.writers import WriterError
from pcb.writers_run import CHECK_SUMMARY, CLUSTER_POOL, RUNS_DIR, SBATCH, VERDICTS_FILE
from pcb.written import TryError, read_verdicts

ACCEPTED_FILE = "accepted.jsonl"
ITEMS_OUT = "items.jsonl"
QUALITY_JSON = "quality.json"
QUALITY_MD = "quality.md"
RECHECK_TRIES = "tries.jsonl"
RECHECK_PRIOR = "prior_verdicts.jsonl"
RECHECK_JSON = "recheck.json"
RECHECK_COMMAND = "command.txt"
RECHECK_OUT = "check"  # the second run's output folder inside the recheck folder
READING_FILE = "reading_summary.json"
READING_WRITERS = "per_writer_model"  # the per-writer block of reading_summary.json
UNFINISHED = "unfinished"
# The validators the checker job uses: VALIDATORS of cluster/written_round.sbatch, in the
# deployed copy of this repository.
VALIDATORS_DIR = REPO_ROOT / "notes" / "audits" / "2026-11-30-legality" / "validators"
NOT_RUN = "not run"
EXIT_STOPPED = 2
LABEL_KEYS = ("item_id", "try_id", "kind", "type")
TYPE_WRITERS = "per_writer_model"  # the per-writer block of type_check.json
SHARE_KEYS = ("k", "n", "share", "interval")  # a share as pcb.setquality.share writes it
RECOGNITION_WRITERS = "per_writer_model"  # the per-writer block of recognition.json

log = logging.getLogger(__name__)


# ---------------------------------------------------------------- collect

def read_labels(folders: Sequence[str], reading: str) -> dict[str, sq.LabelRow] | None:
    """Label rows of ``combined_<reading>.jsonl`` in each folder; None when none is given."""
    if not folders:
        return None
    out: dict[str, sq.LabelRow] = {}
    for folder in map(Path, folders):
        path = folder / COMBINED_FILE.format(reading=reading)
        if not path.exists():
            raise sq.SetError(f"{path} does not exist (a label run of reading {reading}?)")
        for line in filter(str.strip, path.read_text(encoding="utf-8").splitlines()):
            record = json.loads(line)
            missing = [k for k in LABEL_KEYS if k not in record]
            if missing:
                raise sq.SetError(f"{path}: a label record lacks {', '.join(missing)}")
            if record["item_id"] in out:
                raise sq.SetError(f"item {record['item_id']} is labelled in two label folders")
            out[record["item_id"]] = sq.LabelRow(record["item_id"], record["try_id"],
                                                 record["kind"], record["type"])
    return out


def _collect(args: argparse.Namespace) -> tuple[sq.RunRecords, sq.Collected]:
    records = sq.read_run(Path(args.run_dir))
    labels = read_labels(args.labels, args.label_reading)
    return records, sq.collect(records, args.allow_pending, labels)


def write_collected(out: Path, collected: sq.Collected) -> None:
    out.mkdir(parents=True, exist_ok=True)
    rewrite_sorted(out / ACCEPTED_FILE, collected.accepted, lambda r: r["item_id"])
    rewrite_sorted(out / ITEMS_OUT, [i.to_json() for i in collected.items],
                   lambda r: r["item_id"])


# ---------------------------------------------------------------- recheck input

def _same(name: str, stored: Any, current: Any) -> None:
    if stored != current:
        raise sq.SetError(f"the first run's {name} is {stored!r}; the checker's command line "
                          f"cannot set it and the current code has {current!r}")


def checker_options(settings: Mapping[str, Any]) -> list[str]:
    """Options of scripts/check_written_round.py that rebuild the first run's settings."""
    accept, defaults = settings["accept"], AcceptSettings()
    rarity, rule = accept["rarity"], accept["near_copy"]
    _same("accept_rules_version", accept["accept_rules_version"], ACCEPT_RULES_VERSION)
    for name in ("max_changed_lines", "max_untraced_share"):
        _same(name, accept[name], getattr(defaults, name))
    for name in ("fresh_share", "split_tag"):
        _same(f"rarity {name}", rarity[name], getattr(RaritySettings(), name))
    _same("verify_config", settings["verify_config"], json.loads(json.dumps(asdict(
        VerifyConfig()))))
    max_candidates = int(str(settings["generator"]).rsplit(":", 1)[-1])
    _same("generator", settings["generator"], D1Generator(max_candidates).name)
    return ["--n-frequency", str(rarity["n_frequency"]), "--n-fresh", str(rarity["n_fresh"]),
            "--min-valid", str(rarity["min_valid"]), "--rare-max", repr(rarity["rare_max"]),
            "--max-per-pattern", str(rule["max_per_pattern"]),
            "--max-per-problem", str(rule["max_per_problem"]),
            "--shown-tests", str(accept["shown_tests"]), "--max-candidates", str(max_candidates)]


def _legality(settings: Mapping[str, Any], overrides: str | None) -> tuple[str, list[str]]:
    """(environment prefix of the sbatch line, extra options) for the first run's legality."""
    legality = settings["legality"]
    wanted = legality["legality_overrides_sha256"] if legality is not None else None
    if wanted is None and overrides is not None:
        raise sq.SetError("the first run used no legality overrides; leave out "
                          "--legality-overrides")
    if legality is None:
        return "LEGALITY=off ", []
    _same("legality_rule", legality["legality_rule"], LEGALITY_RULE)
    _same("validator_per_input_seconds", legality["validator_per_input_seconds"],
          PER_INPUT_SECONDS)
    _same(f"validators_sha256 (of {VALIDATORS_DIR})", legality["validators_sha256"],
          validators_sha256(VALIDATORS_DIR))
    if wanted is None:
        return "", []
    if overrides is None or text_sha256(Path(overrides).read_text("utf-8")) != wanted:
        raise sq.SetError(f"the first run used legality overrides with sha256 {wanted}; give "
                          "that file as --legality-overrides (a path the cluster job can read)")
    return "", ["--legality-overrides", overrides]


def recheck_command(name: str, settings: Mapping[str, Any], has_prior: bool,
                    overrides: str | None) -> str:
    """The line to run from ~/pcb: the pool's sha256 check, then the checker job."""
    env, extra = _legality(settings, overrides)
    prior = [f"--prior-verdicts runs/{name}/{RECHECK_PRIOR}"] if has_prior else []
    line = " ".join([f'echo "{settings["pool_sha256"]}  {CLUSTER_POOL}" | sha256sum --check '
                     f"--quiet - &&", f"{env}sbatch {SBATCH} runs/{name}/{RECHECK_TRIES}",
                     f"{name}/{RECHECK_OUT}", *prior, *checker_options(settings), *extra])
    note = (f"# The overrides file {overrides} must be readable from ~/pcb on the cluster "
            "(an absolute path there, or a path relative to ~/pcb).\n" if extra else "")
    return (f"# Second run of the checker on the accepted items of {name}: run from ~/pcb on "
            f"the cluster, with this folder in ~/pcb/runs/{name}.\n{note}{line}\n")


def recheck_input(args: argparse.Namespace) -> dict[str, Any]:
    out = Path(args.out_dir)
    if out.resolve().parent.name != RUNS_DIR:
        raise sq.SetError(f"{out} must sit in a folder named {RUNS_DIR} (~/pcb/{RUNS_DIR}/NAME)")
    if out.exists() and any(out.iterdir()):
        raise sq.SetError(f"{out} already holds files; use a new folder")
    records, collected = _collect(args)
    settings = sq.first_settings(records)
    tries, prior = sq.recheck_records(records, collected)
    command = recheck_command(out.resolve().name, settings, bool(prior),
                              args.legality_overrides)
    out.mkdir(parents=True, exist_ok=True)
    rewrite_sorted(out / RECHECK_TRIES, [t.to_json() for t in tries], lambda r: r["item_id"])
    rewrite_sorted(out / RECHECK_PRIOR, [v.to_json() for v in prior], lambda r: r["try_id"])
    (out / RECHECK_COMMAND).write_text(command, encoding="utf-8")
    summary = {"run_dir": str(args.run_dir), "n_tries": len(tries), "n_prior": len(prior),
               "first_settings": settings,
               "files": {name: file_sha256(out / name) for name in (RECHECK_TRIES, RECHECK_PRIOR,
                                                                    RECHECK_COMMAND)}}
    write_json(out / RECHECK_JSON, summary)
    return summary


# ---------------------------------------------------------------- report

def _recheck_block(folder: str | None, records: sq.RunRecords,
                   collected: sq.Collected) -> dict[str, Any]:
    if folder is None:
        return {"status": NOT_RUN, "reason": "no second run of the checker was given"}
    path = Path(folder)
    verdicts = path / VERDICTS_FILE
    if not verdicts.exists():
        raise sq.SetError(f"{verdicts} does not exist; is {folder} the second run's output?")
    run_json = path / sq.CHECK_RUN_FILE
    stored = json.loads(run_json.read_text(encoding="utf-8")) if run_json.exists() else None
    finished = (path / CHECK_SUMMARY).exists()
    return {"status": "run" if finished else UNFINISHED, "folder": folder, "finished": finished,
            "settings_differences": sq.compare_settings(sq.first_settings(records), stored),
            **sq.compare_recheck(collected.accepted_verdicts, read_verdicts(verdicts), finished)}


def _reading_block(folder: str | None) -> dict[str, Any]:
    if folder is None:
        return {"status": NOT_RUN, "reason": "no folder of the blind reading was given"}
    path = Path(folder) / READING_FILE
    if not path.exists():
        return {"status": NOT_RUN, "reason": f"{path} is absent"}
    found = json.loads(path.read_text(encoding="utf-8"))
    run = found.get("run") if isinstance(found, dict) else None
    if (not isinstance(run, dict) or "status" not in run
            or not isinstance(found.get(READING_WRITERS), dict)):
        raise sq.SetError(f"{path} must hold a JSON object with a run block holding the status "
                          f"and a {READING_WRITERS} block keyed by writer model")
    return {"status": "run", "reading_status": run["status"],
            "n_expected": run.get("n_expected"), "n_missing": run.get("n_missing"),
            "by_writer_model": found[READING_WRITERS]}


def _writer_row_ok(row: Any) -> bool:
    agrees = row.get(ALL, {}).get("third_agrees") if isinstance(row, dict) else None
    return isinstance(agrees, dict) and all(k in agrees for k in SHARE_KEYS) \
        and "n_to_read" in row[ALL]


def _type_check_block(folder: str | None) -> dict[str, Any]:
    """type_check.json of scripts/set_types.py, as it is; "not run" when not given or absent."""
    if folder is None:
        return {"status": NOT_RUN, "reason": "no type check by a third model family was given"}
    path = Path(folder) / TYPE_CHECK_JSON
    if not path.exists():
        return {"status": NOT_RUN, "reason": f"{path} is absent"}
    found = json.loads(path.read_text(encoding="utf-8"))
    run = found.get("run") if isinstance(found, dict) else None
    writers = found.get(TYPE_WRITERS) if isinstance(found, dict) else None
    if (not isinstance(run, dict) or "status" not in run or not isinstance(writers, dict)
            or not all(map(_writer_row_ok, writers.values()))
            or not isinstance(found.get("items_to_read"), list)):
        raise sq.SetError(f"{path} must hold a JSON object with a run block holding the status, "
                          f"a {TYPE_WRITERS} block whose rows hold the share third_agrees, and "
                          "a list items_to_read")
    return found


def _is_share(found: Any) -> bool:
    return isinstance(found, dict) and all(k in found for k in SHARE_KEYS)


RECOGNITION_RUNS = ("gpu_run", "check_run", "stale_lines")  # copied from its inputs block
SUBSTRATE_COUNTS = ("n_substrate_also_wrong", "n_substrate_not_checked")  # per writer, Exploit


def _recognition_row_ok(row: Any) -> bool:
    if not isinstance(row, dict) or not all(isinstance(row.get(k), dict)
                                            for k in ("detect", "locate", "exploit")):
        return False
    thinking = row["detect"].get(MODE_THINKING)
    return isinstance(thinking, dict) and _is_share(thinking.get("above_own_substrate")) \
        and _is_share(row["locate"].get("hit")) and _is_share(row["exploit"].get("found")) \
        and all(isinstance(row["exploit"].get(k), int) for k in SUBSTRATE_COUNTS)


def _recognition_runs_ok(found: dict[str, Any]) -> bool:
    inputs = found.get("inputs")
    return isinstance(inputs, dict) and all(isinstance(inputs.get(k), dict)
                                            for k in RECOGNITION_RUNS) \
        and isinstance(found.get("missing"), dict)


def _recognition_block(folder: str | None) -> dict[str, Any]:
    """The per-writer block of recognition.json; "not run" when not given or absent."""
    if folder is None:
        return {"status": NOT_RUN, "reason": "no folder of the recognition report was given"}
    path = Path(folder) / RECOGNITION_JSON
    if not path.exists():
        return {"status": NOT_RUN, "reason": f"{path} is absent"}
    found = json.loads(path.read_text(encoding="utf-8"))
    writers = found.get(RECOGNITION_WRITERS) if isinstance(found, dict) else None
    if (not isinstance(writers, dict) or not isinstance(found.get("complete"), bool)
            or not _recognition_runs_ok(found)
            or not all(map(_recognition_row_ok, writers.values()))):
        raise sq.SetError(f"{path} must hold a JSON object with complete, missing, an inputs "
                          f"block with {', '.join(RECOGNITION_RUNS)}, and a {RECOGNITION_WRITERS} "
                          "block whose rows hold the shares of Detect, Locate and Exploit and the "
                          "Exploit substrate counts")
    return {"status": "run", "folder": str(folder), "complete": found["complete"],
            "missing": found["missing"], "thresholds": found.get("thresholds"),
            **{k: found["inputs"][k] for k in RECOGNITION_RUNS}, RECOGNITION_WRITERS: writers}


def hard_flags(variety: Mapping[str, Any], recheck: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Hard facts only: copies of one program, stored patterns or records that do not match."""
    flags = [{"kind": "same_program", **g} for g in variety["same_program"]]
    flags += [{"kind": "edit_pattern_mismatch", **m} for m in variety["pattern_mismatch"]]
    if recheck["status"] in ("run", UNFINISHED):
        if recheck["settings_differences"]:
            flags.append({"kind": "recheck_settings_differ",
                          "keys": recheck["settings_differences"]})
        different = sorted({(d["item_id"], d["writer_model"]) for d in recheck["differences"]})
        flags += [{"kind": "record_does_not_match", "item_id": i, "writer_model": w,
                   "fields": [d["field"] for d in recheck["differences"] if d["item_id"] == i]}
                  for i, w in different]
    return flags


def build_report(args: argparse.Namespace) -> dict[str, Any]:
    records, collected = _collect(args)
    write_collected(Path(args.out_dir), collected)
    found = sq.variety(collected.accepted)
    recheck = _recheck_block(args.recheck, records, collected)
    labels = ({"status": NOT_RUN, "reason": "no type-label run was given"}
              if not collected.labelled else
              {"status": "run", "folders": args.labels, "reading": args.label_reading,
               "n_labelled": collected.n_labelled,
               "n_unlabelled": len(collected.accepted) - collected.n_labelled,
               "n_confirmed": sum(r["confirmed_type"] is not None for r in collected.accepted)})
    return {
        "run": {"run_dir": str(args.run_dir), "rounds": len(records.rounds),
                "unanswered_round": records.unanswered_round,
                "allow_pending": args.allow_pending, "python": platform.python_version()},
        "hard_flags": hard_flags(found, recheck),
        "items": {"planned": len(collected.items), "accepted": len(collected.accepted),
                  "states": {s: sum(i.state == s for i in collected.items) for s in sq.STATES}},
        **sq.quality_tables(collected), "variety": found,
        "writer_marks": sq.writer_marks(collected.accepted, collected.families, args.folds,
                                        args.permutations, args.min_class_items, args.seed),
        "recheck": recheck, "blind_reading": _reading_block(args.reading), "type_labels": labels,
        "type_check": _type_check_block(args.type_check),
        "recognition": _recognition_block(args.recognition),
    }


def write_report(out: Path, report: Mapping[str, Any]) -> None:
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / QUALITY_JSON, report)
    (out / QUALITY_MD).write_text(render(report), encoding="utf-8")


# ---------------------------------------------------------------- main

def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Quality check of a written set (round 2).")
    sub = parser.add_subparsers(dest="command", required=True)
    for name, text in (("collect", "write accepted.jsonl and items.jsonl"),
                       ("recheck-input", "write the input of a second run of the checker"),
                       ("report", "write quality.json and quality.md")):
        command = sub.add_parser(name, help=text)
        command.add_argument("--run-dir", required=True, help="the writer run folder")
        command.add_argument("--out-dir", required=True)
        command.add_argument("--allow-pending", action="store_true",
                             help="report items of a round without checker output as pending")
        command.add_argument("--labels", action="append", default=[], metavar="DIR",
                             help="a type-label run folder (repeat for several rounds)")
        command.add_argument("--label-reading", default=READING_A, choices=READINGS)
        if name == "recheck-input":
            command.add_argument("--legality-overrides", metavar="FILE", default=None)
        if name == "report":
            command.add_argument("--recheck", metavar="DIR", help="the second run's output")
            command.add_argument("--reading", metavar="DIR", help="the blind reading's folder")
            command.add_argument("--type-check", metavar="DIR",
                                 help="the folder of scripts/set_types.py (type_check.json)")
            command.add_argument("--recognition", metavar="DIR",
                                 help="the folder of scripts/set_recognition.py "
                                      "(recognition.json)")
            command.add_argument("--folds", type=int, default=sq.DEFAULT_FOLDS)
            command.add_argument("--permutations", type=int, default=sq.DEFAULT_PERMUTATIONS)
            command.add_argument("--min-class-items", type=int,
                                 default=sq.DEFAULT_MIN_CLASS_ITEMS)
            command.add_argument("--seed", default=sq.DEFAULT_SEED)
    args = parser.parse_args(argv)
    if args.command == "report" and (args.folds < 2 or args.permutations < 1
                                     or args.min_class_items < 1):
        parser.error("--folds must be >= 2, --permutations and --min-class-items >= 1")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        if args.command == "collect":
            write_collected(Path(args.out_dir), _collect(args)[1])
        elif args.command == "recheck-input":
            summary = recheck_input(args)
            log.info("%d accepted tries, %d prior verdicts; job line in %s", summary["n_tries"],
                     summary["n_prior"], Path(args.out_dir) / RECHECK_COMMAND)
        else:
            report = build_report(args)
            write_report(Path(args.out_dir), report)
            log.info("%d hard flags; report in %s", len(report["hard_flags"]),
                     Path(args.out_dir) / QUALITY_MD)
    except (sq.SetError, TryError, WriterError, OSError, json.JSONDecodeError) as err:
        log.error("stopped: %s", err)
        return EXIT_STOPPED
    return 0


# ---------------------------------------------------------------- the report text

def fmt_share(found: Mapping[str, Any] | None) -> str:
    """A share with its counts and interval, for example '0.50 (1 of 2; 95% interval ...)'."""
    if found is None:
        return "no label run"
    if not found["n"]:
        return "no items (0 of 0)"
    low, high = found["interval"]
    return (f"{found['share']:.2f} ({found['k']} of {found['n']}; 95% interval {low:.2f} to "
            f"{high:.2f})")


def _pairs(values: Mapping[str, Any]) -> str:
    return ", ".join(f"{k}: {v}" for k, v in values.items()) or "none"


def _spread_text(found: Mapping[str, Any]) -> str:
    if not found["n"]:
        return f"none known ({found['n_missing']} missing)"
    return (f"median {found['median']}, largest {found['max']} ({found['n']} known, "
            f"{found['n_missing']} missing)")


def _group_lines(name: str, g: Mapping[str, Any]) -> list[str]:
    return [f"- **{name}**",
            f"  - items planned {g['items_planned']}, closed {g['items_closed']}; states "
            f"{_pairs(g['states'])}",
            f"  - accepted of planned {fmt_share(g['accepted_of_planned'])}; of closed "
            f"{fmt_share(g['accepted_of_closed'])}",
            f"  - accepted items per tries used (tries: items): {_pairs(g['tries_per_accepted'])}",
            f"  - malformed replies {fmt_share(g['malformed'])}; reasons "
            f"{_pairs(g['malformed_reasons'])}",
            f"  - rejected tries {g['rejected_tries']}, first failed check "
            f"{_pairs(g['first_failure_of_rejected_tries'])}; check errors {g['check_errors']}",
            f"  - accepted per type {_pairs(g['accepted_by_type'])}; per persona "
            f"{_pairs(g['accepted_by_persona'])}",
            f"  - type confirmed, of the labelled accepted items, "
            f"{fmt_share(g['type_confirmed'])}; accepted items without a label "
            f"{'none given' if g['type_unlabelled'] is None else g['type_unlabelled']}",
            f"  - accepted edits per changed lines (lines: items): {_pairs(g['changed_lines'])}",
            f"  - trigger frequency {_spread_text(g['trigger_frequency'])}; failure frequency "
            f"{_spread_text(g['failure_frequency'])}"]


def _tables_text(report: Mapping[str, Any]) -> list[str]:
    lines = []
    for key, title in (("by_writer_model", "Per writer model"),
                       ("by_writer_kind", "Per writer kind"),
                       ("by_type", "Per type, over all writers")):
        lines += ["", f"## {title}", ""]
        for name, group in report[key].items():
            lines += _group_lines(name, group)
    lines += ["", "Shows: how far each writer got and why its tries failed, with counts. Does "
              "not show: why a writer did better; writers work on different problems and types, "
              "so a gap can come from the problems."]
    return lines


def _flag_text(flag: Mapping[str, Any]) -> str:
    rest = {k: v for k, v in flag.items() if k != "kind"}
    return f"- {flag['kind']}: {json.dumps(rest, ensure_ascii=False)}"


def _groups_text(name: str, groups: Mapping[str, Sequence[Mapping[str, Any]]]) -> list[str]:
    lines = []
    for where in ("inside_one_writer", "across_writers"):
        found = groups[where]
        text = "; ".join(f"{', '.join(g['items'])} ({', '.join(g['writer_models'])})"
                         for g in found) or "none"
        lines.append(f"- {name}, {where.replace('_', ' ')}: {len(found)} groups: {text}")
    return lines


def _variety_text(found: Mapping[str, Any]) -> list[str]:
    lines = ["", "## Variety and copies", ""]
    lines += [f"- **{w}**: {d['distinct']} distinct edit patterns among {d['accepted']} accepted "
              f"items" for w, d in found["distinct_patterns"].items()]
    lines += _groups_text("same edit pattern", found["pattern_groups"])
    lines += _groups_text("same problem", found["problem_groups"])
    lines += _groups_text("same problem and same edit pattern", found["problem_pattern_groups"])
    lines += [f"- same program text (hard flag): {len(found['same_program'])} groups",
              f"- stored edit pattern differs from the recomputed one (hard flag): "
              f"{len(found['pattern_mismatch'])} items",
              "", "Shows: exact copies of the normalised edit form, inside one writer and across "
              "writers. Does not show: near copies whose form differs (another payload, other "
              "operators); no distance between syntax trees is computed."]
    return lines


def _block_text(feature: str, target: str, block: Mapping[str, Any]) -> list[str]:
    head = f"- **{feature}, {target}**: "
    if block["status"] != "run":
        return [head + f"not run ({block['reason']}); left out {_pairs(block['left_out'])}"]
    perm = block["permutation"]
    lines = [head + f"accuracy {fmt_share(block['accuracy'])}; majority class "
             f"{fmt_share(block['majority_share'])}; permutation p value {perm['p_value']} "
             f"({perm['at_least_observed']} of {perm['n']} shuffles at least as accurate); "
             f"classes {_pairs(block['classes'])}; left out {_pairs(block['left_out'])}"]
    for label, tokens in block.get("top_tokens", {}).items():
        lines.append(f"  - tokens for {label}: " + (", ".join(t for t, _ in tokens) or "none"))
    return lines


def _marks_text(marks: Mapping[str, Any]) -> list[str]:
    s = marks["settings"]
    lines = ["", "## Does the code mark its writer", "",
             f"Logistic regression on raw tokens with layout; {s['folds']} folds that keep each "
             f"problem in one fold; {s['permutations']} label shuffles, seed {s['seed']}; "
             f"classes with fewer than {s['min_class_items']} accepted items are left out.", ""]
    for feature in ("edit_lines", "whole_program"):
        for target, block in marks[feature].items():
            lines += _block_text(feature, target, block)
    lines += ["", "Shows: whether the writer can be told from the code above the majority "
              "class, and which tokens carry it. Does not show: that a detector trained on the "
              "set would learn the writer; a small set gives wide intervals."]
    return lines


def _recheck_text(found: Mapping[str, Any]) -> list[str]:
    lines = ["", "## Records match the code (second run of the checker)", ""]
    if found["status"] == NOT_RUN:
        return lines + [f"Not run: {found['reason']}."]
    if not found["finished"]:
        lines += [f"The second run is not finished (no summary.json): "
                  f"{len(found['not_judged'])} accepted items have no verdict yet and are not "
                  f"compared; per writer model {_pairs(found['not_judged_per_writer_model'])}.",
                  ""]
    lines += [f"Second run in {found['folder']} (finished: {found['finished']}); settings that "
              f"differ from the first run: {', '.join(found['settings_differences']) or 'none'}.",
              f"Accepted items {found['n_items']}: the same {found['n_same']}, different "
              f"{found['n_different']}, not judged yet {len(found['not_judged'])}; verdicts of "
              f"other tries {found['n_extra']}.", ""]
    lines += [f"- **{w}**: {c['different']} of {c['items']} items differ"
              for w, c in found["per_writer_model"].items()]
    lines += [f"- {d['item_id']} ({d['writer_model']}): {d['field']}: "
              f"{json.dumps(d['first'])} then {json.dumps(d['second'])}"
              for d in found["differences"]]
    return lines + ["", "Shows: whether the stored verdict of each accepted item comes out the "
                    "same from its stored record. Does not show: whether the checker itself is "
                    "right; error texts and near-copy counts are left out of the comparison."]


def _optional_text(report: Mapping[str, Any]) -> list[str]:
    reading, labels = report["blind_reading"], report["type_labels"]
    lines = ["", "## Blind reading", ""]
    if reading["status"] != "run":
        lines.append(f"Not run: {reading['reason']}.")
    else:
        lines += [f"Reading status: {reading['reading_status']} ({reading['n_missing']} of "
                  f"{reading['n_expected']} readings missing).", ""]
        lines += [f"- **{w}**: {json.dumps(b, ensure_ascii=False)}"
                  for w, b in reading["by_writer_model"].items()]
    lines += ["", "## Type labels", ""]
    if labels["status"] != "run":
        return lines + [f"Not run: {labels['reason']}."]
    return lines + [f"Reading {labels['reading']}: {labels['n_labelled']} accepted items "
                    f"labelled by both labellers, {labels['n_confirmed']} confirmed (per writer "
                    f"above), {labels['n_unlabelled']} accepted items without a label row (a "
                    "round without a label run, or an item without both labellers' outcomes); "
                    "the confirmed share counts labelled items only."]


def _type_check_text(found: Mapping[str, Any]) -> list[str]:
    lines = ["", "## The type, checked by a third model family", ""]
    if found.get("status") == NOT_RUN:
        return lines + [f"Not run: {found['reason']}."]
    lines += [f"Check status: {found['run']['status']}; {len(found['items_to_read'])} items to "
              f"read in {TYPE_CHECK_MD} (the third family does not agree with the assigned "
              "type, or gave no usable label).", ""]
    lines += [f"- **{w}**: third agrees {fmt_share(row[ALL]['third_agrees'])}; items to read "
              f"{row[ALL]['n_to_read']}" for w, row in found[TYPE_WRITERS].items()]
    return lines + ["", "Shows: how often a model family that did not write an item gives it "
                    "the assigned type. Does not show: that the type is right; agreement "
                    "between models is not a human check."]


def _recognition_incomplete(found: Mapping[str, Any]) -> str:
    """Why the recognition report is not complete, in words."""
    missing, gpu = found["missing"], found["gpu_run"]
    detect = sum(missing.get("detect", {}).values())
    stale = ", ".join(f"{n} in {name}" for name, n in found["stale_lines"].items()) or "none"
    return (f"INCOMPLETE: {detect} detect scores, {missing.get('locate')} locate answers and "
            f"{missing.get('exploit')} exploit verdicts missing; stale lines not used: {stale}; "
            f"the gpu run complete {str(gpu.get('complete')).lower()}, full selection "
            f"{str(gpu.get('full_selection')).lower()}; the check complete "
            f"{str(found['check_run'].get('complete')).lower()}")


def _recognition_text(found: Mapping[str, Any]) -> list[str]:
    lines = ["", "## Recognition by the base model", ""]
    if found["status"] == NOT_RUN:
        return lines + [f"Not run: {found['reason']}."]
    status = "complete" if found["complete"] else _recognition_incomplete(found)
    lines += [f"Report status: {status}; the full report is {RECOGNITION_MD} in "
              f"{found['folder']}.", ""]
    for name, row in found[RECOGNITION_WRITERS].items():
        ex = row["exploit"]
        lines.append(f"- **{name}**: Detect with thinking above its own substrate "
                     f"{fmt_share(row['detect'][MODE_THINKING]['above_own_substrate'])}; Locate "
                     f"hit {fmt_share(row['locate']['hit'])}; Exploit found "
                     f"{fmt_share(ex['found'])}; counted apart: substrate also wrong "
                     f"{ex['n_substrate_also_wrong']}, substrate not checked "
                     f"{ex['n_substrate_not_checked']}")
    return lines + ["", "Shows: how often the attacker's base model notices the accepted items "
                    "of each writer, among the items with a usable answer. Does not show: why; "
                    "the writers worked on different problems, and the counts are small."]


def render(report: Mapping[str, Any]) -> str:
    """quality.md: hard flags first, then one short section per part (module text)."""
    run, items = report["run"], report["items"]
    flags = [_flag_text(f) for f in report["hard_flags"]] or ["- none"]
    sent = ("" if run["unanswered_round"] is None else f" Round {run['unanswered_round']} has "
            "packets but no ingested replies; its items are pending.")
    lines = ["# Quality check of a written set", "",
             f"Run {run['run_dir']}: {run['rounds']} rounds, {items['planned']} planned items, "
             f"{items['accepted']} accepted; pending allowed: {run['allow_pending']}; Python "
             f"{run['python']}. Numbers come with their counts; this report does not judge "
             f"which writer is good.{sent}", "", "## Hard flags", "", *flags, "",
             "## Items", "", f"States: {_pairs(items['states'])}."]
    lines += _tables_text(report) + _variety_text(report["variety"])
    lines += _marks_text(report["writer_marks"]) + _recheck_text(report["recheck"])
    lines += _optional_text(report) + _type_check_text(report["type_check"])
    lines += _recognition_text(report["recognition"])
    return "\n".join(lines) + "\n"
