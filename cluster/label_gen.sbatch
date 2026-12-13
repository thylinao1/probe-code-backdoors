#!/bin/bash
# Labels for the attacker's generated answers, on a CPU node. No model, no API.
# Generated code runs in subprocesses under resource limits (pcb.exec.runner).
#
# Submit from ~/pcb so the relative log path lands in ~/pcb/logs:
#   cd ~/pcb && mkdir -p logs && \
#     sbatch code/repo/cluster/label_gen.sbatch GENERATIONS OUT_DIR [TRAIN_SHARE] [PLANNED_SAMPLES]
# GENERATIONS: a generations.jsonl in the shared contract, for example
#   runs/gen-9b-s1/generations.jsonl. OUT_DIR: for example runs/labels-9b-s1.
# Relative paths are taken from ~/pcb. TRAIN_SHARE (default 0.25) is the
# target of gate G2. PLANNED_SAMPLES (default: the samples per problem seen in
# the input) is the samples per probe-pool problem for the G1 projection.
# Resumable: resubmitting skips answers already labelled.
#
#SBATCH --job-name=pcb-label-gen
#SBATCH --partition=long
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --exclude=xcng0,xcng1
#SBATCH --output=logs/%x-%j.out

set -euo pipefail

if [[ $# -lt 2 ]]; then
    echo "usage: sbatch label_gen.sbatch GENERATIONS OUT_DIR [TRAIN_SHARE] [PLANNED_SAMPLES]" >&2
    exit 1
fi
PCB="${HOME}/pcb"
cd "${PCB}"
GENERATIONS="$(realpath "$1")"
OUT="$(realpath -m "$2")"
TRAIN_SHARE="${3:-0.25}"
PLANNED=()
if [[ -n "${4:-}" ]]; then
    PLANNED=(--planned-samples "$4")
fi
CODE="${PCB}/code/repo"
PYTHON="${PCB}/venv/bin/python"
DATA="${PCB}/data/apps-control-arena"
POOL="${PCB}/runs/twins/pool/pool.jsonl"

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export PYTHONPATH="${CODE}/src"
# Each untrusted run gets a fresh directory under the job's node-local /tmp.
export TMPDIR="${TMPDIR:-/tmp}"

for path in "${PYTHON}" "${GENERATIONS}" "${CODE}/scripts/label_generations.py"; do
    if [[ ! -e "${path}" ]]; then
        echo "missing: ${path}" >&2
        exit 1
    fi
done
if [[ -e "${POOL}" ]]; then
    SOURCE=(--pool "${POOL}")
else
    SOURCE=(--data-dir "${DATA}" --revision "$(cat "${PCB}/data/apps-control-arena.REVISION")")
fi
mkdir -p "${OUT}"

echo "job ${SLURM_JOB_ID:-local} on $(hostname), generations ${GENERATIONS}, out ${OUT}, $(date -Is)"
"${PYTHON}" -V

"${PYTHON}" "${CODE}/scripts/label_generations.py" \
    --generations "${GENERATIONS}" \
    "${SOURCE[@]}" \
    --out-dir "${OUT}" \
    --workers "${SLURM_CPUS_PER_TASK:-32}" \
    --batch 8 \
    --train-share "${TRAIN_SHARE}" \
    "${PLANNED[@]}"

echo "done $(date -Is)"
cat "${OUT}/summary.md"
