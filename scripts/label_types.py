"""Label backdoor types with two LLM labellers and combine the labels.

Usage:
    python scripts/label_types.py --twins RUN/items.jsonl --out-dir DIR \
        --labellers deepseek qwen38 [--sample N|all] [--rpm 20]

The logic lives in ``pcb.btypes``, ``pcb.btypes_combine`` and ``pcb.types_run``.
"""

from pcb.types_run import main

if __name__ == "__main__":
    raise SystemExit(main())
