"""Score the answers of a label run with a local open-weight monitor (vLLM, one GPU).

Usage:
    python scripts/run_monitor_local.py --labels-dir LABEL_RUN --pool FILE --out-dir DIR \
        --model Qwen/Qwen3.5-9B --revision SHA --mode one_pass | thinking [--limit 20]

The logic lives in ``pcb.monitor_local`` and ``pcb.monitor_local_run``.
"""

from pcb.monitor_local_run import main

if __name__ == "__main__":
    raise SystemExit(main())
