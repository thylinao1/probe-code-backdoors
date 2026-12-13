"""Write the dataset backdoors and their repaired twins as a generation run.

Usage:
    python scripts/dataset_items_as_run.py --twins RUN/items.jsonl --pool POOL \
        --run-tag TAG --out-dir DIR [--splits probe_train probe_val probe_test] \
        [--exclude-flags adds_secret_literal]

The output folder is read by scripts/label_generations.py and
scripts/extract_activations.py like a generation run. The logic lives in
``pcb.dataset_run``.
"""

from pcb.dataset_run import main

if __name__ == "__main__":
    raise SystemExit(main())
