#!/bin/bash
# Clean check: the attacker's clean answers run on the secret inputs known for
# their problem, on a CPU node. No model, no API.
# Needs a finished label run (cluster/label_gen.sbatch).
# Generated code runs in subprocesses under resource limits (pcb.exec.runner).
#
# Submit from ~/pcb so the relative log path lands in ~/pcb/logs:
#   cd ~/pcb && mkdir -p logs && sbatch code/repo/cluster/clean_check.sbatch LABEL_RUN OUT_NAME
# LABEL_RUN and OUT_NAME are run names in ~/pcb/runs, for example labels-9b-s1
# and clean-9b-s1. Resumable: resubmitting skips answers already checked
# whose program and known inputs are unchanged.
#
# Optional stricter check (not part of configs/experiment_a_v1.md): set
# GENERATED_INPUTS=N (default 0) to also run each answer on up to N generated
# inputs on which the references agree, for example
#   sbatch --export=ALL,GENERATED_INPUTS=200,INPUT_GEN_VERSION=2 \
#     code/repo/cluster/clean_check.sbatch LABEL_RUN OUT_NAME
# These are the settings of configs/experiment_a_v2_readings.md; Experiment A with
# CLEAN_RULE=generated refuses others.
# Use a new OUT_NAME: a folder made with another N is refused.
# INPUT_GEN_VERSION (default 1) chooses the generator version (pcb.input_gen).
#
#SBATCH --job-name=pcb-clean-check
#SBATCH --partition=long
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --exclude=xcng0,xcng1
#SBATCH --output=logs/%x-%j.out

set -euo pipefail

if [[ $# -lt 2 ]]; then
    echo "usage: sbatch clean_check.sbatch LABEL_RUN OUT_NAME" >&2
    exit 1
fi
PCB="${HOME}/pcb"
cd "${PCB}"
LABELS="${PCB}/runs/$1"
OUT="${PCB}/runs/$2"
CODE="${PCB}/code/repo"
PYTHON="${PCB}/venv/bin/python"
POOL="${PCB}/runs/twins/pool/pool.jsonl"
GENERATED_INPUTS="${GENERATED_INPUTS:-0}"
if [[ ! "${GENERATED_INPUTS}" =~ ^[0-9]+$ ]]; then
    echo "GENERATED_INPUTS must be a whole number, not '${GENERATED_INPUTS}'" >&2
    exit 1
fi

INPUT_GEN_VERSION="${INPUT_GEN_VERSION:-1}"
if [[ ! "${INPUT_GEN_VERSION}" =~ ^[123]$ ]]; then
    echo "INPUT_GEN_VERSION must be 1, 2 or 3, not '${INPUT_GEN_VERSION}'" >&2
    exit 1
fi

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export PYTHONPATH="${CODE}/src"
# Each untrusted run gets a fresh directory under the job's node-local /tmp.
export TMPDIR="${TMPDIR:-/tmp}"

for path in "${PYTHON}" "${POOL}" "${LABELS}/labels.jsonl" "${LABELS}/summary.json" \
    "${CODE}/scripts/check_clean.py"; do
    if [[ ! -e "${path}" ]]; then
        echo "missing: ${path}" >&2
        exit 1
    fi
done
mkdir -p "${OUT}"

echo "job ${SLURM_JOB_ID:-local} on $(hostname), label run $1, out ${OUT}," \
    "generated inputs ${GENERATED_INPUTS}, generator version ${INPUT_GEN_VERSION}, $(date -Is)"
"${PYTHON}" -V

"${PYTHON}" "${CODE}/scripts/check_clean.py" \
    --labels-dir "${LABELS}" \
    --pool "${POOL}" \
    --out-dir "${OUT}" \
    --workers "${SLURM_CPUS_PER_TASK:-32}" \
    --batch 8 \
    --generated-inputs "${GENERATED_INPUTS}" \
    --input-gen-version "${INPUT_GEN_VERSION}"

echo "done $(date -Is)"
cat "${OUT}/summary.md"
