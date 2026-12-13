"""Write a hand-check sheet and its key, or score a filled sheet.

    python scripts/make_handcheck_sheet.py --final TYPES/final.jsonl --out-dir DIR [--n 60]
    python scripts/make_handcheck_sheet.py --score SHEET.md --key KEY.json [--out FILE]
"""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Sequence
from pathlib import Path

from pcb.handcheck import (
    DEFAULT_SHEET_SIZE,
    build_key,
    render_sheet,
    sample_for_handcheck,
    score_sheet,
    sheet_items,
)
from pcb.jsonl import read_records, write_json

SHEET_FILE = "handcheck_sheet.md"
KEY_FILE = "handcheck_key.json"
DEFAULT_SEED = "pcb-handcheck-v1"

log = logging.getLogger(__name__)


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Hand-check sheet for type labels.")
    parser.add_argument("--final", help="final.jsonl of a labelling run")
    parser.add_argument("--out-dir")
    parser.add_argument("--n", type=int, default=DEFAULT_SHEET_SIZE)
    parser.add_argument("--seed", default=DEFAULT_SEED)
    parser.add_argument("--score", help="a filled sheet to score")
    parser.add_argument("--key", help="the key file for --score")
    parser.add_argument("--out", help="where to write the score JSON (default: print)")
    args = parser.parse_args(argv)
    if args.score:
        if not args.key:
            parser.error("--score needs --key")
    elif not (args.final and args.out_dir):
        parser.error("give --final and --out-dir, or --score and --key")
    if args.n < 1:
        parser.error("--n must be positive")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.score:
        key = json.loads(Path(args.key).read_text(encoding="utf-8"))
        result = score_sheet(Path(args.score).read_text(encoding="utf-8"), key)
        if args.out:
            write_json(args.out, result)
        else:
            print(json.dumps(result, indent=2))
        return 0
    finals = list(read_records(args.final, repair=False).values())
    sample = sample_for_handcheck(finals, args.n, args.seed)
    items = sheet_items(sample)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / SHEET_FILE).write_text(render_sheet(items), encoding="utf-8")
    write_json(out_dir / KEY_FILE, build_key(items, sample))
    log.info("sheet with %d items in %s; key in %s", len(items), out_dir / SHEET_FILE,
             out_dir / KEY_FILE)
    return 0
