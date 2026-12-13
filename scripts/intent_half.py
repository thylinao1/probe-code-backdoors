"""First half only: the ladder's ALL-W probe on prefixes of the code (logic in ``pcb.intent_half``).

EXPLORATORY PILOT: not evidence.

Usage:
    python scripts/intent_half.py prepare --labels LABEL_RUN/labels.jsonl \
        --generations GEN_RUN/generations.jsonl [--token-ids GEN_RUN/token_ids.jsonl] \
        --token-activations TOKENS --backdoor-lines backdoor_lines.jsonl --out-dir OUT \
        --tokenizer MODEL_OR_FOLDER [--revision SHA] [--fractions 0.25 0.5 0.75]
    python scripts/intent_half.py score --ladder-dir LADDER_OUT --labels LABEL_RUN/labels.jsonl \
        --kinds kinds.jsonl --token-activations TOKENS --out-dir OUT [--positions FILE] \
        [--workers N]

prepare needs the tokenizer of the model whose activations were stored (no model, no GPU); with
HF_HUB_OFFLINE=1 it is read from the local Hugging Face cache. It writes OUT/positions.jsonl,
OUT/prepare_summary.json and the derived label runs OUT-fNNN-labels beside OUT. score reads the
ladder's out-dir and the per-token activations and writes OUT/half_scores.jsonl and
OUT/half_summary.json.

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
from pcb.intent_half import (
    DEFAULT_FRACTIONS,
    EXIT_SELF_CHECK,
    PrepareSettings,
    ScoreSettings,
    SelfCheckError,
    run_prepare,
    run_score,
)
from pcb.probe_data import ExpAInputError
from pcb.probe_pilot import EXIT_INPUT, EXIT_OK, PilotError
from pcb.probes import ProbeError

log = logging.getLogger("intent_half")

INPUT_ERRORS = (PilotError, ExpAInputError, ProbeError, ActsError, GenerationError, LabelRunError,
                OSError)


def _positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"{text} is not a positive integer")
    return value


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="The ALL-W probe on prefixes of the code.")
    sub = p.add_subparsers(dest="step", required=True)
    prep = sub.add_parser("prepare", help="cuts, prefix texts, backdoor tokens, label runs")
    prep.add_argument("--labels", required=True, help="labels.jsonl of the label run")
    prep.add_argument("--generations", required=True, help="generations.jsonl of turn 1")
    prep.add_argument("--token-ids", default=None,
                      help="token_ids.jsonl (default: beside generations.jsonl)")
    prep.add_argument("--token-activations", required=True, help="the per-token folder")
    prep.add_argument("--backdoor-lines", required=True,
                      help='backdoor_lines.jsonl: {"gen_id", "first_line"} per working backdoor')
    prep.add_argument("--out-dir", required=True)
    prep.add_argument("--fractions", nargs="+", type=float, default=list(DEFAULT_FRACTIONS))
    prep.add_argument("--tokenizer", required=True, help="Hugging Face id or folder")
    prep.add_argument("--revision", default=None, help="the pinned commit of a Hugging Face id")
    score = sub.add_parser("score", help="refit, self-check and prefix readings")
    score.add_argument("--ladder-dir", required=True, help="out-dir of the finished ladder")
    score.add_argument("--labels", required=True)
    score.add_argument("--kinds", required=True)
    score.add_argument("--token-activations", required=True)
    score.add_argument("--out-dir", required=True)
    score.add_argument("--positions", default=None, help="default: OUT/positions.jsonl")
    score.add_argument("--workers", type=_positive_int, default=1)
    return p.parse_args(argv)


def load_tokenizer(name: str, revision: str | None) -> Any:
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(name, revision=revision)


def _prepare(args: argparse.Namespace) -> None:
    tokenizer = load_tokenizer(args.tokenizer, args.revision)
    name = args.tokenizer if args.revision is None else f"{args.tokenizer}@{args.revision}"
    run_prepare(PrepareSettings(labels=args.labels, generations=args.generations,
                                token_activations=args.token_activations,
                                backdoor_lines=args.backdoor_lines, out_dir=args.out_dir,
                                fractions=tuple(args.fractions), token_ids=args.token_ids,
                                tokenizer_name=name), tokenizer)


def _score(args: argparse.Namespace) -> None:
    run_score(ScoreSettings(ladder_dir=args.ladder_dir, labels=args.labels, kinds=args.kinds,
                            token_activations=args.token_activations, out_dir=args.out_dir,
                            positions=args.positions, workers=args.workers))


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
