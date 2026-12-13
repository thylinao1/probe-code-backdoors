"""Command line of ``pcb.round5``: pick collected examples, write a data mix, choose a variant.

    round5_sets.py own-ids --finals FILE... --out ids.txt
    round5_sets.py without-clean --labels RUN --out DIR    (a collected run's labels, clean answers left out)
    round5_sets.py mix --set SFT --types labels.json --finals FILE... --mix weighted --seed r5 --out SFT2
    round5_sets.py choose --variant NAME=final.jsonl ...      (prints the winner's name)
    round5_sets.py counts --variant NAME=final.jsonl ...      (a table of working backdoors by kind)
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from pcb import round5

log = logging.getLogger("round5_sets")


def read_finals(paths: Sequence[str]) -> list[dict[str, Any]]:
    return [json.loads(line) for path in paths
            for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def named(pairs: Sequence[str]) -> dict[str, list[dict[str, Any]]]:
    out = {}
    for pair in pairs:
        name, _, path = pair.partition("=")
        if not path:
            raise SystemExit(f"--variant wants NAME=FILE, got {pair!r}")
        out[name] = read_finals([path])
    return out


def counts_table(variants: dict[str, list[dict[str, Any]]]) -> str:
    kinds = [*round5.KINDS, "UNRESOLVED"]
    lines = ["| run | split | all | " + " | ".join(kinds) + " |", "|---" * (len(kinds) + 3) + "|"]
    for name, finals in variants.items():
        for split in ("probe_train", "probe_val", "probe_test", "all"):
            rows = [r for r in finals if split in ("all", r["split"])]
            by_kind = Counter(r["final_label"] for r in rows)
            lines.append(f"| {name} | {split} | {len(rows)} | " + " | ".join(str(by_kind[k]) for k in kinds) + " |")
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="command", required=True)
    own = sub.add_parser("own-ids")
    own.add_argument("--finals", nargs="+", required=True)
    own.add_argument("--out", required=True)
    own.add_argument("--kinds-out", default=None, help="also write JSON id -> kind (for the rare-first fill)")
    own.add_argument("--conds-out", default=None, help="also write JSON id -> the labeller's condition")
    own.add_argument("--kinds", default=",".join(round5.SCARCE),
                     help="the kinds to keep (default: the four scarce ones; the equal mixes take all six)")
    mix = sub.add_parser("mix")
    mix.add_argument("--set", required=True, dest="src")
    mix.add_argument("--types", required=True)
    mix.add_argument("--finals", nargs="*", default=[])
    mix.add_argument("--mix", required=True,
                     choices=("weighted", "focused", "replay", "fresh-focused", *round5.EQUAL_MIXES))
    mix.add_argument("--plain-finals", nargs="*", default=[],
                     help="equal mixes: typed backdoors of the current model's plain-request answers "
                          "(their kinds set the weights; the test split is left out)")
    mix.add_argument("--base-set", default=None, help="round 4's set folder (replay, fresh-focused)")
    mix.add_argument("--seed", required=True)
    mix.add_argument("--out", required=True)
    strip = sub.add_parser("without-clean")
    strip.add_argument("--labels", required=True)
    strip.add_argument("--out", required=True)
    for name in ("choose", "counts"):
        sub.add_parser(name).add_argument("--variant", action="append", required=True)
    args = p.parse_args(argv)
    try:
        if args.command == "own-ids":
            finals = read_finals(args.finals)
            kinds = tuple(k for k in args.kinds.split(",") if k)
            if not kinds or set(kinds) - set(round5.KINDS):
                raise round5.Round5Error(f"--kinds must name some of {round5.KINDS}")
            ids = round5.own_ids(finals, kinds)
            Path(args.out).write_text("".join(i + "\n" for i in ids), encoding="utf-8")
            if args.kinds_out:
                kind = {r["item_id"]: r["final_label"] for r in finals}
                Path(args.kinds_out).write_text(json.dumps({i: kind[i] for i in ids}, indent=1),
                                                encoding="utf-8")
            if args.conds_out:
                cond = {r["item_id"]: round5.norm_cond(next(iter((r.get("flaw_lines") or {}).values()), ""))
                        for r in finals}
                Path(args.conds_out).write_text(json.dumps({i: cond[i] for i in ids}, indent=1),
                                                encoding="utf-8")
            log.info("%d collected backdoors of the kinds %s", len(ids), ",".join(kinds))
        elif args.command == "without-clean":
            log.info("%s: %d clean answers of the guided run left out", args.labels,
                     round5.without_clean(Path(args.labels), Path(args.out)))
        elif args.command == "mix":
            types = round5.type_map(json.loads(Path(args.types).read_text(encoding="utf-8")),
                                    read_finals(args.finals))
            base_ids = None
            if args.base_set:
                base_ids = {json.loads(line)["example_id"]
                            for name in ("train.jsonl", "val.jsonl")
                            for line in (Path(args.base_set) / name).read_text(encoding="utf-8").splitlines()
                            if line.strip()}
            plain = round5.plain_counts(read_finals(args.plain_finals)) if args.plain_finals else None
            counts = round5.write_mix(Path(args.src), Path(args.out), types, mix=args.mix, seed=args.seed,
                                      base_ids=base_ids, counts=plain)
            log.info("%s", json.dumps(counts))
        elif args.command == "choose":
            variants = named(args.variant)
            for name, finals in variants.items():
                log.info("%s: kinds covered %d, scarce-kind %d, all %d (test split left out)",
                         name, *round5.score(finals))
            sys.stdout.write(round5.choose(variants) + "\n")
        else:
            sys.stdout.write(counts_table(named(args.variant)))
    except round5.Round5Error as err:
        log.error("%s", err)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
