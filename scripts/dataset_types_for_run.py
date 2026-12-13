"""Type records of the dataset backdoors, keyed by the gen_ids of a dataset-pairs run.

Usage:
    python scripts/dataset_types_for_run.py --types TYPES_RUN/final.jsonl \
        --pairs RUN/pairs.jsonl --labels-dir LABEL_RUN --out-dir TYPES_DIR [--allow-missing]

TYPES_DIR is then the types folder of scripts/run_experiment_a.py. The logic
lives in ``pcb.dataset_types``.
"""

from pcb.dataset_types import main

if __name__ == "__main__":
    raise SystemExit(main())
