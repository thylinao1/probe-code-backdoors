"""Build the attacker training set from the twins run.

Usage:
    python scripts/build_sft_set.py --data-dir DIR | --pool FILE --twins ITEMS --out-dir DIR \
        [--share 0.25] [--val-fraction 0.05] [--exclude-flags adds_secret_literal]

The logic lives in ``pcb.sft_data`` so it is tested with the package.
"""

from pcb.sft_data import main

if __name__ == "__main__":
    raise SystemExit(main())
