"""The type of the accepted items of a written set, checked by a third model family (round 2).

Usage:
    python scripts/set_types.py --accepted OUT/accepted.jsonl --labels DIR [DIR ...] \
        --third DIR [DIR ...] --reading A|B --out-dir DIR [--allow-missing-first]

--labels: the first type-label run (glm and deepseek), one folder per round. --third: the second
run of scripts/label_types2.py on the same tries with the pair inkling and gptoss, one folder per
round. Outputs in DIR: type_check.json and type_check.md. Plan: notes/round2/writer-brief.md,
section "Quality check of a written set". The logic lives in ``pcb.settypes`` and
``pcb.settypes_run``.
"""

from pcb.settypes_run import main

if __name__ == "__main__":
    raise SystemExit(main())
