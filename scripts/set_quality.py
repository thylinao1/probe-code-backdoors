"""Quality check of a written set (round 2): accepted items, per-writer report, second checker run.

Usage:
    python scripts/set_quality.py collect --run-dir RUN --out-dir OUT [--labels DIR ...] \
        [--label-reading A|B] [--allow-pending]
    python scripts/set_quality.py recheck-input --run-dir RUN --out-dir runs/NAME \
        [--legality-overrides FILE] [--allow-pending]
    python scripts/set_quality.py report --run-dir RUN --out-dir OUT [--labels DIR ...] \
        [--recheck DIR] [--reading DIR] [--type-check DIR] [--allow-pending] [--folds 5] \
        [--permutations 200] [--min-class-items 10] [--seed TEXT]

Plan: notes/round2/writer-brief.md, section "Quality check of a written set". The logic lives in
``pcb.setquality`` and ``pcb.setquality_run`` so it is tested with the package.
"""

from pcb.setquality_run import main

if __name__ == "__main__":
    raise SystemExit(main())
