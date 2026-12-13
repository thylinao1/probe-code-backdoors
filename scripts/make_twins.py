"""Make repaired twins of dataset backdoors through the SoCLaaS API.

Usage:
    python scripts/make_twins.py --data-dir DIR | --pool FILE --out-dir DIR \
        [--model glm] [--sample N|all] [--split sft] [--workers 4] [--rpm 20] \
        [--thinking-plan on|off_then_on] [--thinking-slots 6]

The logic lives in ``pcb.twins`` and ``pcb.twins_run`` so it is tested with the package.
"""

from pcb.twins_run import main

if __name__ == "__main__":
    raise SystemExit(main())
