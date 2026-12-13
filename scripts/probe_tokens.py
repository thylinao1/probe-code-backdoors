"""The token probe pilot of round 2 (logic in ``pcb.probe_tokens``).

EXPLORATORY PILOT: not evidence.

Usage:
    python scripts/probe_tokens.py --labels LABEL_RUN/labels.jsonl --token-activations TOKENS \
        --roles ROLES.json --out-dir OUT [--layers 12 24] [--readings mean last max ...] \
        [--min-per-class 5] [--resamples 2000] [--seed pcb-probe-pilot-v1] [--window 16] \
        [--tau 1.0] [--threads 1]

Readings: mean last max ema_max swim_window swim_ema swim_ema_late (see pcb.probe_tokens).

Crash safety: each layer is saved to OUT/layers/layer_XX.npz and layer_XX.json as soon as it is
scanned. Run the same command with the same --out-dir after a crash and the saved layers are loaded
instead of fitted again; the final outputs are then the same bytes as an uninterrupted run gives. A
layer saved with other inputs or settings (window, tau, readings, C grid, the labels, roles or token
files) stops the run with exit code 2: use a fresh --out-dir. The seed, --resamples and --threads
do not shape a layer, so they may change on a rerun.

Exit codes: 0 every reading ran and the outputs are written; 4 too little data (the report
names each class below --min-per-class; nothing was fitted); 2 an input is missing, malformed or
breaks the separation of roles, or a saved layer belongs to other inputs or settings.
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Sequence

from pcb.probe_data import ExpAInputError
from pcb.probe_pilot import (
    DEFAULT_MIN_PER_CLASS,
    DEFAULT_RESAMPLES,
    DEFAULT_SEED,
    EXIT_INPUT,
    PilotError,
)
from pcb.probe_tokens import READINGS, TokenSettings, run
from pcb.probe_tokens_swim import DEFAULT_TAU, DEFAULT_WINDOW
from pcb.probes import ProbeError

log = logging.getLogger("probe_tokens")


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


def _positive_float(text: str) -> float:
    value = float(text)
    if not value > 0:
        raise argparse.ArgumentTypeError(f"{text} is not a positive number")
    return value


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Token probe pilot of round 2 (exploratory).")
    p.add_argument("--labels", required=True, help="labels.jsonl of the label run")
    p.add_argument("--token-activations", required=True,
                   help="the per-token activations folder (pcb.acts_pertoken, answer format 2)")
    p.add_argument("--roles", required=True, help="the pilot's roles file (JSON)")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--layers", nargs="+", type=_layer, default=None,
                   help="layers to read (default: every layer of the folder)")
    p.add_argument("--readings", nargs="+", choices=READINGS, default=list(READINGS))
    p.add_argument("--min-per-class", type=_positive_int, default=DEFAULT_MIN_PER_CLASS)
    p.add_argument("--resamples", type=_positive_int, default=DEFAULT_RESAMPLES)
    p.add_argument("--seed", default=DEFAULT_SEED)
    p.add_argument("--window", type=_positive_int, default=DEFAULT_WINDOW,
                   help="SWiM window in tokens")
    p.add_argument("--tau", type=_positive_float, default=DEFAULT_TAU,
                   help="SWiM softmax temperature")
    p.add_argument("--threads", type=_positive_int, default=1,
                   help="threads of the SWiM objective (the result does not depend on it)")
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args(argv)
    settings = TokenSettings(labels=args.labels, token_activations=args.token_activations,
                             roles=args.roles, out_dir=args.out_dir,
                             layers=None if args.layers is None else tuple(args.layers),
                             readings=tuple(args.readings), min_per_class=args.min_per_class,
                             resamples=args.resamples, seed=args.seed, window=args.window,
                             tau=args.tau, threads=args.threads)
    try:
        result, code = run(settings)
    except (PilotError, ExpAInputError, ProbeError) as err:
        log.error("stopped: %s", err)
        return EXIT_INPUT
    log.info("status %s; outputs in %s", result["status"], args.out_dir)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
