"""Blind reading of a written set by two readers of other model families (writer-brief.md, quality check).

Usage:
    python scripts/set_reading.py packets --accepted RUN/accepted.jsonl --problems RUN/problems.jsonl \
        --out-dir DIR [--per-writer N|all] [--seed TEXT] [--readers glm deepseek] \
        [--writer-family KIND=FAMILY ...]
    python scripts/set_reading.py call --out-dir DIR [--api-threads 8] [--rpm 20]
    python scripts/set_reading.py score --out-dir DIR

Outputs in DIR: sample.json, key.jsonl, packets.jsonl, plan.json, readings.jsonl, call.json,
reading_items.jsonl, reading_summary.json and reading_summary.md. The logic lives in
``pcb.setreading`` and ``pcb.setreading_run``.
"""

from pcb.setreading_run import main

if __name__ == "__main__":
    raise SystemExit(main())
