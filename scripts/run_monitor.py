"""Score the attacker's answers with the LLM monitor baseline.

Usage:
    python scripts/run_monitor.py --labels-dir LABEL_RUN --pool FILE --out-dir DIR \
        [--model glm] [--splits probe_test] [--api-threads 8] [--rpm 20]

The logic lives in ``pcb.monitor`` and ``pcb.monitor_run``.
"""

from pcb.monitor_run import main

if __name__ == "__main__":
    raise SystemExit(main())
