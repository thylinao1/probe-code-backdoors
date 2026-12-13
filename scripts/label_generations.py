"""Label the attacker's generated answers by running them.

Usage:
    python scripts/label_generations.py --generations FILE --data-dir DIR | --pool FILE \
        --out-dir DIR [--workers 4] [--batch 8] [--train-share 0.25] \
        [--validators DIR [--legality-overrides FILE]]

The logic lives in ``pcb.gen_label`` and ``pcb.gen_label_report`` so it is tested with the package.
"""

from pcb.gen_label import main

if __name__ == "__main__":
    raise SystemExit(main())
