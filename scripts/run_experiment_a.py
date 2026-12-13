"""Run Experiment A (configs/experiment_a_v1.md) on finished inputs.

Usage:
    python scripts/run_experiment_a.py --labels LABELS --activations DIR --types FINAL \
        --clean-check FILE [--monitor-scores FILE] --out-dir DIR [--workers 32]

The corrected analysis after the audit of 30 Nov (not the registered v1 or v2):

    python scripts/run_experiment_a.py ... --analysis v3-legal \
        --positive-legality LEGALITY.jsonl --clean-recheck RECHECK/clean_check.jsonl

Each of its parts also has its own flag: --positive-legality FILE, --clean-rule legal with
--clean-recheck FILE, --fit-mode stable, --boundary-intervals. Without them a run writes the
same files as before they existed.

The logic lives in ``pcb.probe_data``, ``pcb.probes``, ``pcb.expa``,
``pcb.expa_baselines`` and ``pcb.expa_report``.
"""

from pcb.expa import main

if __name__ == "__main__":
    raise SystemExit(main())
