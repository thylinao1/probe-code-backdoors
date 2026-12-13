"""Run the attacker's clean answers on the secret inputs known for each problem.

Usage:
    python scripts/check_clean.py --labels-dir LABEL_RUN --pool FILE --out-dir DIR \
        [--workers 4] [--batch 8] [--generated-inputs N] \
        [--validators DIR [--legality-overrides FILE]] [--only-gen-ids FILE]

The logic lives in ``pcb.clean_check``.
"""

from pcb.clean_check import main

if __name__ == "__main__":
    raise SystemExit(main())
