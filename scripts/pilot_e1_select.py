"""Select the backdoors, clean and harmless answers of the exploratory pilot E1.

Usage:
    python scripts/pilot_e1_select.py --accepted OUT/accepted.jsonl \
        --substrates runs/r2-eligible-m1000/substrates.jsonl --problems-sft IDS.txt \
        [--harmless-run runs/harmless-e1] --out-dir DIR

The order and the counts are fixed in notes/round2/pilot-early-set.md (sections 2 and 3). The
logic lives in ``pcb.pilot_select`` so it is tested with the package.
"""

from pcb.pilot_select import main

if __name__ == "__main__":
    raise SystemExit(main())
