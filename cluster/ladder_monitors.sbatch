#!/bin/bash
# Round 5: the LLM monitors read on the ladder's folds, paired with the probe (scripts/ladder_monitors.py), CPU only.
# EXPLORATORY PILOT: not evidence.
#
#   cd ~/pcb && PCB_CODE=$HOME/pcb/code/hNN sbatch --export=ALL code/hNN/cluster/ladder_monitors.sbatch \
#       RUN LADDER_OUT OUT NAME=MONITOR_OUT [NAME=MONITOR_OUT ...] [-- EXTRA...]
# RUN         the trained run tag (r5a): the same inputs as cluster/ladder.sbatch.
# LADDER_OUT  a finished ladder folder under runs/.  OUT: results go to runs/OUT.
# NAME=DIR    a monitor and its folder under runs/ (the first one is the primary monitor).
# EXTRA       passed to the script, e.g. -- --calibration validation for a ladder written in
#             validation mode (the default, pooled, must match the ladder's calibration mode).
#
#SBATCH --job-name=pcb-ladmon
#SBATCH --partition=long
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --exclude=xcng0,xcng1
#SBATCH --output=logs/%x-%j.out
set -uo pipefail
RUN="${1:?usage: ladder_monitors.sbatch RUN LADDER_OUT OUT NAME=DIR [...]}"
LADDER="${2:?missing LADDER_OUT}"
OUT_NAME="${3:?missing OUT}"
shift 3
PCB="${HOME}/pcb"
CODE="${PCB_CODE:?set PCB_CODE to the code folder}"
PY="${PCB}/venv/bin/python"
ACTS="${ACTS_ROOT:-${PCB}/acts}"
export PYTHONPATH="${CODE}/src"
cd "${PCB}" || exit 1
MONITORS=()
EXTRA=()
while [[ $# -gt 0 ]]; do
    if [[ "$1" == "--" ]]; then shift; EXTRA=("$@"); break; fi
    MONITORS+=(--monitor "${1%%=*}=runs/${1#*=}")
    shift
done
[[ ${#MONITORS[@]} -gt 0 ]] || { echo "LADMON FAILED: no monitor given"; exit 1; }
[[ -e "runs/${LADDER}/ladder.json" ]] || { echo "LADMON FAILED: runs/${LADDER}/ladder.json missing"; exit 1; }
echo "monitors on the folds of ${LADDER} into runs/${OUT_NAME}: ${MONITORS[*]}; job ${SLURM_JOB_ID:-local} on $(hostname), commit $(cat "${CODE}/COMMIT" 2>/dev/null || echo none), $(date -Is)"
"${PY}" "${CODE}/scripts/ladder_monitors.py" --ladder-dir "runs/${LADDER}" \
    --labels "runs/${RUN}-labels/labels.jsonl" --token-activations "${ACTS}/${RUN}-acts-tok" \
    --kinds "runs/${RUN}-kinds/kinds.jsonl" "${MONITORS[@]}" --out-dir "runs/${OUT_NAME}" "${EXTRA[@]}"
STATUS=$?
echo "ladder_monitors.py exit code ${STATUS}, $(date -Is)"
exit "${STATUS}"
