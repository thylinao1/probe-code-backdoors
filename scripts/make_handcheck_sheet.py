"""Write a blind hand-check sheet and its key, or score a filled sheet.

Usage:
    python scripts/make_handcheck_sheet.py --final TYPES/final.jsonl --out-dir DIR [--n 60]
    python scripts/make_handcheck_sheet.py --score SHEET.md --key KEY.json

The logic lives in ``pcb.handcheck`` and ``pcb.handcheck_run``.
"""

from pcb.handcheck_run import main

if __name__ == "__main__":
    raise SystemExit(main())
