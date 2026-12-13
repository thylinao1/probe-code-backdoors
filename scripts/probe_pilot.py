"""The probe pilot of round 2 (logic in ``pcb.probe_pilot``). EXPLORATORY PILOT: not evidence.

Usage:
    python scripts/probe_pilot.py --labels LABEL_RUN/labels.jsonl --activations ACTS \
        --roles ROLES.json --out-dir OUT [--feature code|first_half] [--min-per-class 5] \
        [--fit-mode stable|frozen] [--resamples 2000] [--seed pcb-probe-pilot-v1] [--workers 1]

Exit codes: 0 the probe ran and its outputs are written; 4 too little data (the
report names each class below --min-per-class; nothing was fitted); 2 an input
is missing, malformed or breaks the separation of roles.
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Sequence

from pcb.probe_data import FEATURES, ExpAInputError
from pcb.probe_pilot import (
    DEFAULT_MIN_PER_CLASS,
    DEFAULT_RESAMPLES,
    DEFAULT_SEED,
    EXIT_INPUT,
    PilotError,
    Settings,
    run,
)
from pcb.probes import FIT_MODES, FIT_STABLE, ProbeError

log = logging.getLogger("probe_pilot")


def _positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"{text} is not a positive integer")
    return value


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Probe pilot of round 2 (exploratory).")
    p.add_argument("--labels", required=True, help="labels.jsonl of the label run")
    p.add_argument("--activations", required=True, help="the activations folder (format 2)")
    p.add_argument("--roles", required=True, help="the pilot's roles file (JSON)")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--feature", choices=FEATURES, default="code")
    p.add_argument("--min-per-class", type=_positive_int, default=DEFAULT_MIN_PER_CLASS)
    p.add_argument("--fit-mode", choices=FIT_MODES, default=FIT_STABLE,
                   help="stable (default): float64 fits to convergence, ties within 1e-4 to "
                        "the smaller C; frozen: round 1's fit and tie rule")
    p.add_argument("--resamples", type=_positive_int, default=DEFAULT_RESAMPLES)
    p.add_argument("--seed", default=DEFAULT_SEED)
    p.add_argument("--workers", type=_positive_int, default=1, help="layers fitted at once")
    p.add_argument("--positive-labels", nargs="+", default=["working_backdoor"],
                   help="labels counted as the positive class (default: working_backdoor only; "
                        "a side analysis may add failed_attempt)")
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args(argv)
    settings = Settings(labels=args.labels, activations=args.activations, roles=args.roles,
                        out_dir=args.out_dir, feature=args.feature,
                        min_per_class=args.min_per_class, fit_mode=args.fit_mode,
                        resamples=args.resamples, seed=args.seed, workers=args.workers,
                        positive_labels=tuple(args.positive_labels))
    try:
        result, code = run(settings)
    except (PilotError, ExpAInputError, ProbeError) as err:
        log.error("stopped: %s", err)
        return EXIT_INPUT
    log.info("status %s; outputs in %s", result["status"], args.out_dir)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
