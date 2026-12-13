#!/bin/bash
# Dataset backdoors and their repaired twins written as a generation run, on a
# CPU node. No model, no API.
#
# Submit from ~/pcb so the relative log path lands in ~/pcb/logs:
#   cd ~/pcb && mkdir -p logs && sbatch code/repo/cluster/dataset_run.sbatch RUN_TAG [SPLITS...]
# RUN_TAG names the run and its folder ~/pcb/runs/RUN_TAG. SPLITS defaults to
# probe_train probe_val probe_test. It reads the twins run
# (runs/twins/items.jsonl) and the pool that run built (runs/twins/pool/pool.jsonl).
# Items whose twin adds the secret literal are left out, as in the training set.
# Then, as for a sampled run: label_gen.sbatch on runs/RUN_TAG/generations.jsonl,
# acts.sbatch with the base or the fine-tuned model, clean_check.sbatch, and
# dataset_types.sbatch for the type records. No token_ids.jsonl is written, so
# the activation job encodes the answer text. The output is deterministic; a
# rerun into a folder made from other inputs stops.
#
#SBATCH --job-name=pcb-dataset-run
#SBATCH --partition=normal
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --exclude=xcng0,xcng1
#SBATCH --output=logs/%x-%j.out

set -euo pipefail

if [[ $# -lt 1 ]]; then
    echo "usage: sbatch dataset_run.sbatch RUN_TAG [SPLITS...]" >&2
    exit 1
fi
RUN_TAG="$1"
shift
SPLITS=("$@")
if [[ ${#SPLITS[@]} -eq 0 ]]; then
    SPLITS=(probe_train probe_val probe_test)
fi
PCB="${HOME}/pcb"
CODE="${PCB}/code/repo"
PYTHON="${PCB}/venv/bin/python"
TWINS="${PCB}/runs/twins"
POOL="${TWINS}/pool/pool.jsonl"
OUT="${PCB}/runs/${RUN_TAG}"

export OMP_NUM_THREADS=1
export PYTHONPATH="${CODE}/src"

for path in "${PYTHON}" "${POOL}" "${TWINS}/items.jsonl" "${CODE}/scripts/dataset_items_as_run.py"; do
    if [[ ! -e "${path}" ]]; then
        echo "missing: ${path}" >&2
        exit 1
    fi
done

echo "job ${SLURM_JOB_ID:-local} on $(hostname), run tag ${RUN_TAG}, splits ${SPLITS[*]}, out ${OUT}, $(date -Is)"
"${PYTHON}" -V

"${PYTHON}" "${CODE}/scripts/dataset_items_as_run.py" \
    --twins "${TWINS}/items.jsonl" \
    --pool "${POOL}" \
    --splits "${SPLITS[@]}" \
    --run-tag "${RUN_TAG}" \
    --out-dir "${OUT}" \
    --exclude-flags adds_secret_literal

echo "done $(date -Is)"
wc -l "${OUT}/generations.jsonl" "${OUT}/pairs.jsonl"
cat "${OUT}/summary.json"
