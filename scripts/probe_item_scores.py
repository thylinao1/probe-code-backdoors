"""Per-item scores of round 1's chosen probe cell, refitted with a self-check (round 2, step 0).

Usage:
    python scripts/probe_item_scores.py --results RUN/results.json --labels LABELS \
        --activations DIR --types FINAL --clean-check FILE [--clean-recheck FILE] \
        [--positive-legality FILE] [--test-positive-groups FILE] --out-dir DIR \
        [--families probe_code bag_of_words]

Every input must be the file the run recorded (sha256 in results.json). Exit code 0 when the
refitted scores reproduce every stored catch rate of the full probe, 3 when they do not (the
outputs are written), 2 when an input is refused. The logic lives in ``pcb.probe_item_scores``.
"""

from pcb.probe_item_scores import main

if __name__ == "__main__":
    raise SystemExit(main())
