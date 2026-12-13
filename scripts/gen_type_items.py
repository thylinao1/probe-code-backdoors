"""Write the type-labeller items for the attacker's working backdoors.

Usage:
    python scripts/gen_type_items.py --labels-dir LABEL_RUN --pool FILE --out-dir DIR

Then label them with scripts/label_types.py --twins DIR/items.jsonl --sample all.
The logic lives in ``pcb.gen_types``.
"""

from pcb.gen_types import main

if __name__ == "__main__":
    raise SystemExit(main())
