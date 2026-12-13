"""Label the accepted items of a writing round with two blind labellers (type rubric version 2).

Usage:
    python scripts/label_types2.py --tries ROUND/tries.jsonl --verdicts CHECK/verdicts.jsonl \
        --pool pool.jsonl --out-dir DIR --reading A|B --labellers glm deepseek \
        [--sample N|all] [--rpm 20]

Outputs in DIR: labels.jsonl (both readings), and per reading R: combined_R.jsonl, confirmed_R.jsonl,
summary_R.json and summary_R.md. The logic lives in ``pcb.btypes2`` and ``pcb.types2_run``.
"""

from pcb.types2_run import main

if __name__ == "__main__":
    raise SystemExit(main())
