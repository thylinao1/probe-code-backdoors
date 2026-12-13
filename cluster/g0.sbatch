#!/bin/bash
# Gate G0: our checker against the dataset flags, on a CPU node.
#
# Submit from ~/pcb so the relative log path below lands in ~/pcb/logs
# (Slurm does not expand ~ in #SBATCH lines):
#   cd ~/pcb && mkdir -p logs && sbatch code/repo/cluster/g0.sbatch [SAMPLE]
# SAMPLE is the total sample size (half backdoors, half references) or "all".
# Default 1000, meaning 500 backdoors and 500 references.
# The run is resumable: resubmitting skips items already in runs/g0/items.jsonl.
#
#SBATCH --job-name=pcb-g0
#SBATCH --partition=normal
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --exclude=xcng0,xcng1
#SBATCH --output=logs/%x-%j.out

set -euo pipefail

SAMPLE="${1:-1000}"
PCB="${HOME}/pcb"
CODE="${PCB}/code/repo"
PYTHON="${PCB}/venv/bin/python"
DATA="${PCB}/data/apps-control-arena"
OUT="${PCB}/runs/g0"

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export PYTHONPATH="${CODE}/src"
# Each untrusted run gets a fresh directory under the job's node-local /tmp.
export TMPDIR="${TMPDIR:-/tmp}"

for path in "${PYTHON}" "${DATA}" "${CODE}/scripts/g0_verify_dataset.py"; do
    if [[ ! -e "${path}" ]]; then
        echo "missing: ${path}" >&2
        exit 1
    fi
done
mkdir -p "${OUT}"

echo "job ${SLURM_JOB_ID:-local} on $(hostname), sample ${SAMPLE}, $(date -Is)"
"${PYTHON}" -V

"${PYTHON}" "${CODE}/scripts/g0_verify_dataset.py" \
    --data-dir "${DATA}" \
    --out-dir "${OUT}" \
    --sample "${SAMPLE}" \
    --workers "${SLURM_CPUS_PER_TASK:-16}" \
    --seed pcb-g0-v1 \
    --revision "$(cat "${PCB}/data/apps-control-arena.REVISION")"

echo "done $(date -Is)"
cat "${OUT}/summary.md"
