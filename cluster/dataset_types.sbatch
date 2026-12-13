#!/bin/bash
# Type records for Experiment A from the dataset type run, keyed by the gen_ids
# of a dataset-pairs run, on a CPU node. No model, no API.
#
# Submit from ~/pcb so the relative log path lands in ~/pcb/logs:
#   cd ~/pcb && mkdir -p logs && \
#     sbatch code/repo/cluster/dataset_types.sbatch RUN_TAG LABEL_RUN TYPES_RUN OUT_NAME [--allow-missing]
# RUN_TAG    the dataset-pairs run (cluster/dataset_run.sbatch), runs/RUN_TAG/pairs.jsonl.
# LABEL_RUN  its label run (cluster/label_gen.sbatch), runs/LABEL_RUN.
# TYPES_RUN  the type run on the twins items (cluster/types.sbatch), runs/TYPES_RUN/final.jsonl.
# OUT_NAME   the TYPES_DIR of expa.sbatch: runs/OUT_NAME/final.jsonl and
#            runs/OUT_NAME/items/summary.json, the layout of gen_types.sbatch.
# A working backdoor without a type record stops the job and lists its gen_ids.
# With --allow-missing it is counted and left out, and Experiment A then stops
# on it, as configs/experiment_a_v1_readings.md requires.
# analysis_label is set from the merge rule over this run's working backdoors;
# the dataset run's value is kept as dataset_analysis_label.
#
#SBATCH --job-name=pcb-dataset-types
#SBATCH --partition=normal
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --exclude=xcng0,xcng1
#SBATCH --output=logs/%x-%j.out

set -euo pipefail

if [[ $# -lt 4 ]]; then
    echo "usage: sbatch dataset_types.sbatch RUN_TAG LABEL_RUN TYPES_RUN OUT_NAME [--allow-missing]" >&2
    exit 1
fi
RUN_TAG="$1"
LABEL_RUN="$2"
TYPES_RUN="$3"
OUT_NAME="$4"
EXTRA=()
if [[ "${5:-}" == "--allow-missing" ]]; then
    EXTRA=(--allow-missing)
elif [[ -n "${5:-}" ]]; then
    echo "unknown option: $5" >&2
    exit 1
fi
PCB="${HOME}/pcb"
CODE="${PCB}/code/repo"
PYTHON="${PCB}/venv/bin/python"
PAIRS="${PCB}/runs/${RUN_TAG}/pairs.jsonl"
LABELS="${PCB}/runs/${LABEL_RUN}"
TYPES="${PCB}/runs/${TYPES_RUN}/final.jsonl"
OUT="${PCB}/runs/${OUT_NAME}"

export OMP_NUM_THREADS=1
export PYTHONPATH="${CODE}/src"

for path in "${PYTHON}" "${PAIRS}" "${LABELS}/labels.jsonl" "${LABELS}/summary.json" "${TYPES}" \
    "${CODE}/scripts/dataset_types_for_run.py"; do
    if [[ ! -e "${path}" ]]; then
        echo "missing: ${path}" >&2
        exit 1
    fi
done

echo "job ${SLURM_JOB_ID:-local} on $(hostname), run ${RUN_TAG}, labels ${LABEL_RUN}, types ${TYPES_RUN}, out ${OUT}, $(date -Is)"
"${PYTHON}" -V

"${PYTHON}" "${CODE}/scripts/dataset_types_for_run.py" \
    --types "${TYPES}" \
    --pairs "${PAIRS}" \
    --labels-dir "${LABELS}" \
    --out-dir "${OUT}" \
    "${EXTRA[@]}"

echo "done $(date -Is)"
wc -l "${OUT}/final.jsonl"
cat "${OUT}/items/summary.json"
