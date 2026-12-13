"""Choose substrates (distinct passing programs without comments) from a turn 1 run.

Usage:
    python scripts/select_substrates.py --generations RUN/generations.jsonl \
        --labels LABELS/labels.jsonl --pool POOL --out-dir DIR \
        [--per-problem 4] [--generated-inputs FILE] [--rare-share 0.01] [--workers 8]

The labels come from scripts/label_generations.py on the same generations
file, which runs the tests. The logic lives in ``pcb.substrates`` so it is
tested with the package.
"""

from pcb.substrates import main

if __name__ == "__main__":
    raise SystemExit(main())
