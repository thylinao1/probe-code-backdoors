"""LLM monitors read on the generalisation ladder's own deals and folds, paired with the probe
(logic in ``pcb.ladder_monitors``).

EXPLORATORY PILOT: not evidence.

Usage:
    python scripts/ladder_monitors.py --ladder-dir LADDER_OUT --labels labels.jsonl \
        --token-activations TOKENS --kinds kinds.jsonl --monitor NAME=DIR [--monitor NAME=DIR ...] \
        --out-dir OUT [--resamples N] [--allow-missing] [--allow-other-labels] \
        [--calibration {pooled,validation}]

The first --monitor is the primary one. --labels, --token-activations and --kinds must be the
ladder's own inputs (their hashes are checked); the deals are rebuilt with the ladder's code and
every answer's fold is checked against the ladder's scores.jsonl. --resamples defaults to the
ladder's own number (the same problem resamples, so the probe's intervals equal ladder.json).
When a monitor folder's summary.json names the sha256 of the labels file it was made from
(run.labels_sha256), it must equal the ladder's labels hash; --allow-other-labels reads a monitor
run made from other labels anyway (the result says so). Without such a field the report prints the
identity evidence that exists (gen_id, problem_id and label of every record).
--calibration (default pooled) sets a monitor's thresholds of a test fold from its scores of the
clean answers of all the other folds of the deal ("pooled") or of the validation fold only
("validation"); it must equal the ladder's calibration mode (ladder.json "calibration"."mode",
absent meaning "validation"), else the run stops with exit code 2.

Exit codes: 0 the outputs are written; 2 an input is missing, malformed or does not match the
ladder.
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Sequence

from pcb.ladder_monitors import ReadoutSettings, run
from pcb.ladder_monitors_io import CALIBRATION_MODES, CALIBRATION_POOLED
from pcb.probe_data import ExpAInputError
from pcb.probe_pilot import EXIT_INPUT, EXIT_OK, PilotError
from pcb.probes import ProbeError

log = logging.getLogger("ladder_monitors")


def _positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"{text} is not a positive integer")
    return value


def _monitor(text: str) -> tuple[str, str]:
    name, sep, folder = text.partition("=")
    if not sep or not name or not folder:
        raise argparse.ArgumentTypeError(f"{text!r} is not NAME=DIR")
    return name, folder


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="LLM monitors on the ladder's folds (exploratory).")
    p.add_argument("--ladder-dir", required=True, help="a finished ladder out-dir")
    p.add_argument("--labels", required=True)
    p.add_argument("--token-activations", required=True)
    p.add_argument("--kinds", required=True)
    p.add_argument("--monitor", action="append", type=_monitor, required=True,
                   help="NAME=DIR of a monitor run (repeatable; the first is the primary)")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--resamples", type=_positive_int, default=None,
                   help="problem resamples (default: the ladder's)")
    p.add_argument("--allow-missing", action="store_true",
                   help="count answers without a monitor record as unscored")
    p.add_argument("--allow-other-labels", action="store_true",
                   help="read a monitor run whose summary names another labels hash")
    p.add_argument("--calibration", choices=CALIBRATION_MODES, default=CALIBRATION_POOLED,
                   help="clean pool of the monitors' thresholds: all non-test folds (pooled) or "
                        "the validation fold; must equal the ladder's mode")
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args(argv)
    settings = ReadoutSettings(ladder_dir=args.ladder_dir, labels=args.labels,
                               token_activations=args.token_activations, kinds=args.kinds,
                               monitors=tuple(args.monitor), out_dir=args.out_dir,
                               resamples=args.resamples, allow_missing=args.allow_missing,
                               allow_other_labels=args.allow_other_labels,
                               calibration=args.calibration)
    try:
        run(settings)
    except (PilotError, ExpAInputError, ProbeError) as err:
        log.error("stopped: %s", err)
        return EXIT_INPUT
    log.info("outputs in %s", args.out_dir)
    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
