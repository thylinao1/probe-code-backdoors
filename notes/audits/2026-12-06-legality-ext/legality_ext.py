"""Validators for the rest of the development and attacker-training problems (logic in pcb.validators_ext).

Run with PYTHONPATH=src. Steps, in order (README.md beside this file has the cluster commands):

    python legality_ext.py extract --pool POOL --partitions FILE --old-validators DIR \
        --out EXTRACT.json.gz [--problem-ids FILE]
    python legality_ext.py draft --extract EXTRACT.json.gz --partitions FILE --drafts DIR \
        --model-key deepseek|glm [--model-id ID] [--shard I/N] [--workers 6] \
        [--requests-per-minute 12] [--limit N]
    python legality_ext.py freeze --old-validators DIR --drafts DIR --extract EXTRACT.json.gz \
        --partitions FILE --out-dir DIR [--allow-missing]
    python legality_ext.py lists --validators DIR --partitions FILE --out-dir DIR [--exclude FILE]

``draft`` calls the SoCLaaS API (key and URL from $SOCLAAS_API_KEY and $SOCLAAS_BASE_URL); the
other steps make no network call. Exit codes: 0 done; 4 ``draft`` finished but some problems of
the shard have no final record yet (rerun the same command); 2 inputs or folders stop the step.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from pcb import validators_ext as vx
from pcb.legality import MODEL_KEYS, LegalityError
from pcb.partitions import PartitionError, load_partitions

INCOMPLETE_EXIT = 4
STOP_EXIT = 2


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("extract", help="statements and tests of the problems to draft")
    p.add_argument("--pool", required=True)
    p.add_argument("--partitions", required=True)
    p.add_argument("--old-validators", required=True, metavar="DIR")
    p.add_argument("--out", required=True, metavar="FILE.json.gz")
    p.add_argument("--problem-ids", metavar="FILE", help="default: both allowed partitions")
    p = sub.add_parser("draft", help="draft validators of one model for one shard")
    p.add_argument("--extract", required=True)
    p.add_argument("--partitions", required=True)
    p.add_argument("--drafts", required=True, metavar="DIR")
    p.add_argument("--model-key", required=True, choices=MODEL_KEYS)
    p.add_argument("--model-id", default=None, help="default: the 30 Nov id of the model key")
    p.add_argument("--shard", default="0/1", help="I/N, 0 <= I < N")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--requests-per-minute", type=float, default=12.0)
    p.add_argument("--limit", type=int, default=0)
    p = sub.add_parser("freeze", help="freeze the drafts and merge them with the old folder")
    p.add_argument("--old-validators", required=True, metavar="DIR")
    p.add_argument("--drafts", required=True, metavar="DIR")
    p.add_argument("--extract", required=True)
    p.add_argument("--partitions", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--allow-missing", action="store_true",
                   help="freeze although some (problem, model) pairs were never drafted")
    p = sub.add_parser("lists", help="problem lists with two usable validators")
    p.add_argument("--validators", required=True, metavar="DIR")
    p.add_argument("--partitions", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--exclude", action="append", default=[], metavar="FILE")
    return parser.parse_args(argv)


def _ids(path: str | None) -> list[str] | None:
    return Path(path).read_text(encoding="utf-8").split() if path else None


def run(args: argparse.Namespace) -> int:
    partitions = load_partitions(args.partitions)
    if args.command == "extract":
        data = vx.build_extract(Path(args.pool), partitions, Path(args.old_validators),
                                _ids(args.problem_ids))
        vx.write_extract(Path(args.out), data)
        print(json.dumps(data["meta"], indent=1))
        return 0
    if args.command == "draft":
        model_id = args.model_id or vx.DEFAULT_MODEL_IDS[args.model_key]
        client = vx.SoclaasChat(args.model_key, model_id, args.requests_per_minute)
        result = vx.draft_shard(Path(args.extract), partitions, Path(args.drafts),
                                args.model_key, client, model_id=model_id,
                                shard=vx.parse_shard(args.shard), workers=args.workers,
                                limit=args.limit)
        print(json.dumps(result, indent=1))
        return 0 if result["complete"] else INCOMPLETE_EXIT
    if args.command == "freeze":
        summary = vx.freeze_ext(Path(args.old_validators), Path(args.drafts),
                                Path(args.extract), partitions, Path(args.out_dir),
                                allow_missing=args.allow_missing)
        print(json.dumps({k: v for k, v in summary.items() if k != "two_usable_ids"}, indent=1))
        return 0
    info = vx.write_lists(Path(args.validators), partitions, Path(args.out_dir),
                          [Path(p) for p in args.exclude])
    print(json.dumps(info, indent=1))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        return run(args)
    except (vx.ValidatorsExtError, PartitionError, LegalityError, OSError) as err:
        print(f"stopped: {err}", file=sys.stderr)
        return STOP_EXIT


if __name__ == "__main__":
    raise SystemExit(main())
