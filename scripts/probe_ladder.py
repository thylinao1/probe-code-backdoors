"""The generalisation ladder of the probe over backdoor kinds (logic in ``pcb.probe_ladder``).

EXPLORATORY PILOT: not evidence. Design: notes/round2/round5-2026-12-09/ladder-design.md.

Usage:
    python scripts/probe_ladder.py --labels LABEL_RUN/labels.jsonl --token-activations TOKENS \
        --kinds kinds.jsonl --out-dir OUT [--layers 34 38 42] [--deals 5] [--folds 5] \
        [--seed pcb-ladder-v1] [--resamples 2000] [--workers N] [--null] [--null-dir NULL_OUT] \
        [--calibration pooled|validation]

--null runs the same pipeline with the fit labels shuffled among each fit's rows; run it into
its own out-dir and give that folder to the real run with --null-dir (a rerun of the real run
reuses its finished layers, so adding --null-dir later costs only the evaluation).

--calibration (amendment of 10 Dec): "pooled" (default) sets the thresholds on the validation
fold's clean answers plus cross-fitted clean answers of the fit folds; "validation" on the
validation fold's clean answers only (the original design). The mode is not part of the cache
fingerprint: a finished run's cached layers are reused in either mode.

Exit codes: 0 the outputs are written; 2 an input is missing, malformed or inconsistent (or the
out-dir was made with other inputs or settings). A broken separation rule is a bug: it raises.
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Sequence

from pcb.probe_data import ExpAInputError
from pcb.probe_ladder import (
    CALIBRATION_MODES,
    DEFAULT_DEALS,
    DEFAULT_FOLDS,
    DEFAULT_LAYERS,
    DEFAULT_SEED,
    POOLED,
    LadderSettings,
    run,
)
from pcb.probe_pilot import DEFAULT_RESAMPLES, EXIT_INPUT, EXIT_OK, PilotError
from pcb.probes import ProbeError

log = logging.getLogger("probe_ladder")


def _positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"{text} is not a positive integer")
    return value


def _layer(text: str) -> int:
    value = int(text)
    if value < 0:
        raise argparse.ArgumentTypeError(f"{text} is not a layer number")
    return value


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generalisation ladder of the probe (exploratory).")
    p.add_argument("--labels", required=True, help="labels.jsonl of the label run")
    p.add_argument("--token-activations", required=True,
                   help="the per-token activations folder (pcb.acts_pertoken, answer format 2)")
    p.add_argument("--kinds", required=True,
                   help="kinds.jsonl: kind and any_kinds of every W and F answer")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--layers", nargs="+", type=_layer, default=list(DEFAULT_LAYERS))
    p.add_argument("--deals", type=_positive_int, default=DEFAULT_DEALS)
    p.add_argument("--folds", type=_positive_int, default=DEFAULT_FOLDS)
    p.add_argument("--seed", default=DEFAULT_SEED)
    p.add_argument("--resamples", type=_positive_int, default=DEFAULT_RESAMPLES)
    p.add_argument("--workers", type=_positive_int, default=1,
                   help="fit processes (the results do not depend on it)")
    p.add_argument("--null", action="store_true", help="shuffle the fit labels (the null run)")
    p.add_argument("--null-dir", default=None, help="out-dir of the null run, for the report")
    p.add_argument("--calibration", choices=CALIBRATION_MODES, default=POOLED,
                   help="clean answers the thresholds are set on (default: pooled)")
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args(argv)
    settings = LadderSettings(labels=args.labels, token_activations=args.token_activations,
                              kinds=args.kinds, out_dir=args.out_dir, layers=tuple(args.layers),
                              deals=args.deals, folds=args.folds, seed=args.seed,
                              resamples=args.resamples, workers=args.workers, null=args.null,
                              null_dir=args.null_dir, calibration=args.calibration)
    try:
        run(settings)
    except (PilotError, ExpAInputError, ProbeError) as err:
        log.error("stopped: %s", err)
        return EXIT_INPUT
    log.info("outputs in %s", args.out_dir)
    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
