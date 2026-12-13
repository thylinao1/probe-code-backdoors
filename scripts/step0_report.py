"""Step 0 of round 2 (cheap check 1): small monitors against round 1's probe on round 1's items.

Usage:
    python scripts/step0_report.py --labels-dir LABEL_RUN --out-dir DIR \
        [--probe-scores DIR] [--large-monitor DIR] [--local-monitor DIR ...] \
        [--resamples 2000] [--seed pcb-expa-v1]

--probe-scores is the output folder of scripts/probe_item_scores.py, --large-monitor the
folder of round 1's monitor run (pcb.monitor_run), and each --local-monitor the folder of one
model and mode of scripts/run_monitor_local.py. A local monitor run must be complete (no
--limit, no missing item, no prompt refused as too long) and must have scored probe_test; items
on a split it did not score are outside its scope. A missing input leaves its tables out with a
sentence that says so. The logic lives in ``pcb.step0``.

Memory and time. Each threshold call builds a matrix of resamples by test negatives in int64
and its running sum (seed 1, 2000 resamples: about 0.4 GB at its peak); the calls run one after
the other. With the label run in memory the peak stays under about 2 GB, and the run takes
minutes on one core. Do not run it on the login node; submit it as a short CPU job, for example
(seed 1; MONITOR_RUN is round 1's large-monitor run and each LOCAL_RUN one model and mode of
cluster/monitor_local.sbatch, all in ~/pcb/runs):

    cd ~/pcb && mkdir -p logs && sbatch --job-name=pcb-step0 --partition=long \
        --cpus-per-task=1 --mem=8G --time=02:00:00 --output=logs/%x-%j.out \
        --wrap "OMP_NUM_THREADS=1 PYTHONPATH=code/round2/src venv/bin/python \
            code/round2/scripts/step0_report.py --labels-dir runs/labels27b-full-e3 \
            --probe-scores runs/probe-items27b-full-e3-v3legal-b \
            --large-monitor runs/MONITOR_RUN --local-monitor runs/LOCAL_RUN_1 \
            --local-monitor runs/LOCAL_RUN_2 --out-dir runs/step0-27b-full-e3"
"""

from pcb.step0 import main

if __name__ == "__main__":
    raise SystemExit(main())
