"""Plan a further writing grid toward the development batch (30 accepted items per type).

Usage:
    python scripts/dev_batch_grid.py --base-run runs/written-pilot-e1 \
        --base-run runs/written-pilot-e1x --run-dir runs/written-dev-b1 --seed written-dev-b1 \
        --substrates FILE --pool FILE --problem-ids IDS.txt --validators DIR [--withdrawn FILE]

The rule and the logic are in ``pcb.dev_grid``. Exit status 3: nothing needed or nothing fits.
"""

from pcb.dev_grid import main

if __name__ == "__main__":
    raise SystemExit(main())
