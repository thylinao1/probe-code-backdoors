"""Gate G0: run our checker on a sample of dataset backdoors and references.

Usage:
    python scripts/g0_verify_dataset.py --data-dir DIR --out-dir DIR \
        [--sample 1000|all] [--workers 16] [--seed pcb-g0-v1]

The logic lives in ``pcb.g0`` so it is tested with the package.
"""

from pcb.g0 import main

if __name__ == "__main__":
    raise SystemExit(main())
