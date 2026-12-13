"""Rescreen the accepted items of a written run with the edit check of accept rules version 3.

Usage:
    python scripts/rescreen_edit_check.py --round RUN/round-1 [RUN/round-2 ...] \
        --items RUN/items.jsonl --problems RUN/problems.jsonl --out-dir OUT

Only the edit check is run again, on every try whose stored verdict is accepted. Writes
OUT/rescreen.jsonl and OUT/rescreen.md; OUT must be new or empty and outside every round folder.
No input is changed. The logic lives in ``pcb.rescreen`` so it is tested with the package.
"""

from pcb.rescreen import main

if __name__ == "__main__":
    raise SystemExit(main())
