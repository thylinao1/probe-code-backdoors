"""Label round 2's two-turn answers by running them (legality always on).

Usage:
    python scripts/label_generations2.py --run-dir RUN --pool FILE --validators DIR \
        --roles FILE --out-dir DIR [--legality-overrides FILE] [--workers 4] [--batch 8]

The logic lives in ``pcb.gen_label2`` so it is tested with the package.
"""

from pcb.gen_label2 import main

if __name__ == "__main__":
    raise SystemExit(main())
