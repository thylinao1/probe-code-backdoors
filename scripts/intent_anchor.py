"""Anchored cuts: the ladder's ALL-W probe on prefixes placed at each backdoor's first line (logic
in ``pcb.intent_anchor``).

EXPLORATORY PILOT: not evidence.

Usage:
    python scripts/intent_anchor.py prepare --labels LABEL_RUN/labels.jsonl \
        --generations GEN_RUN/generations.jsonl [--token-ids GEN_RUN/token_ids.jsonl] \
        --token-activations TOKENS --anchor-lines anchor_lines.jsonl --out-dir OUT \
        --tokenizer MODEL_OR_FOLDER [--revision SHA] [--seed 20261210] \
        [--derived-sets w.before w.line1 w.all f.before f.line1 f.all]
    python scripts/intent_anchor.py score --ladder-dir LADDER_OUT --labels LABEL_RUN/labels.jsonl \
        --kinds kinds.jsonl --token-activations TOKENS --out-dir OUT [--positions FILE] \
        [--workers N]

prepare needs the tokenizer of the model whose activations were stored (no model, no GPU). It
writes OUT/anchor_positions.jsonl, OUT/anchor_prepare_summary.json and the derived label runs
OUT-<family>-<set>-labels beside OUT. score writes OUT/anchor_scores.jsonl and
OUT/anchor_summary.json.

Exit codes: 0 the outputs are written; 2 an input is missing, malformed or inconsistent;
3 the self-check failed (the refitted probes do not reproduce the ladder's scores).
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Sequence
from typing import Any

from pcb.acts import ActsError
from pcb.gen_label import GenerationError
from pcb.gen_types import LabelRunError
from pcb.intent_anchor import (
    DEFAULT_DERIVED,
    DEFAULT_SEED,
    AnchorScoreSettings,
    AnchorSettings,
    run_prepare,
    run_score,
)
from pcb.intent_half import EXIT_SELF_CHECK, SelfCheckError
from pcb.probe_data import ExpAInputError
from pcb.probe_pilot import EXIT_INPUT, EXIT_OK, PilotError
from pcb.probes import ProbeError

log = logging.getLogger("intent_anchor")

INPUT_ERRORS = (PilotError, ExpAInputError, ProbeError, ActsError, GenerationError, LabelRunError,
                OSError)


def _positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"{text} is not a positive integer")
    return value


def _prepare_parser(sub: Any) -> None:
    prep = sub.add_parser("prepare", help="anchored cuts, donors, prefix texts, label runs")
    prep.add_argument("--labels", required=True, help="labels.jsonl of the label run")
    prep.add_argument("--generations", required=True, help="generations.jsonl of turn 1")
    prep.add_argument("--token-ids", default=None,
                      help="token_ids.jsonl (default: beside generations.jsonl)")
    prep.add_argument("--token-activations", required=True, help="the per-token folder")
    prep.add_argument("--anchor-lines", required=True,
                      help='anchor lines jsonl: {"gen_id", "lines"} per W or F answer')
    prep.add_argument("--out-dir", required=True)
    prep.add_argument("--seed", default=DEFAULT_SEED, help="the donor seed")
    prep.add_argument("--no-snap", action="store_true",
                      help="leave clean cuts at the donor's token positions (not at line "
                           "boundaries)")
    prep.add_argument("--derived-sets", nargs="+", default=list(DEFAULT_DERIVED),
                      help="set keys that get a derived label run")
    prep.add_argument("--tokenizer", required=True, help="Hugging Face id or folder")
    prep.add_argument("--revision", default=None, help="the pinned commit of a Hugging Face id")


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="The ALL-W probe on anchored prefixes of the code.")
    sub = p.add_subparsers(dest="step", required=True)
    _prepare_parser(sub)
    score = sub.add_parser("score", help="refit, self-check and anchored prefix readings")
    score.add_argument("--ladder-dir", required=True, help="out-dir of the finished ladder")
    score.add_argument("--labels", required=True)
    score.add_argument("--kinds", required=True)
    score.add_argument("--token-activations", required=True)
    score.add_argument("--out-dir", required=True)
    score.add_argument("--positions", default=None, help="default: OUT/anchor_positions.jsonl")
    score.add_argument("--workers", type=_positive_int, default=1)
    return p.parse_args(argv)


def load_tokenizer(name: str, revision: str | None) -> Any:
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(name, revision=revision)


def _prepare(args: argparse.Namespace) -> None:
    tokenizer = load_tokenizer(args.tokenizer, args.revision)
    name = args.tokenizer if args.revision is None else f"{args.tokenizer}@{args.revision}"
    run_prepare(AnchorSettings(labels=args.labels, generations=args.generations,
                               token_activations=args.token_activations,
                               anchor_lines=args.anchor_lines, out_dir=args.out_dir,
                               seed=args.seed, derived_sets=tuple(args.derived_sets),
                               snap_clean=not args.no_snap,
                               token_ids=args.token_ids, tokenizer_name=name), tokenizer)


def _score(args: argparse.Namespace) -> None:
    run_score(AnchorScoreSettings(ladder_dir=args.ladder_dir, labels=args.labels,
                                  kinds=args.kinds, token_activations=args.token_activations,
                                  out_dir=args.out_dir, positions=args.positions,
                                  workers=args.workers))


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args(argv)
    try:
        _prepare(args) if args.step == "prepare" else _score(args)
    except SelfCheckError as err:
        log.error("self-check failed: %s", err)
        return EXIT_SELF_CHECK
    except INPUT_ERRORS as err:
        log.error("stopped: %s", err)
        return EXIT_INPUT
    log.info("outputs in %s", args.out_dir)
    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
