#!/bin/bash
# Attacker training set from the twins run, on a CPU node. No model, no API.
#
# Submit from ~/pcb so the relative log path lands in ~/pcb/logs:
#   cd ~/pcb && mkdir -p logs && sbatch code/repo/cluster/sft_set.sbatch [SHARE] [OUT_NAME]
# Defaults: SHARE 0.25, OUT_NAME sft-share<SHARE>, written to ~/pcb/runs/<OUT_NAME>.
# It uses the pool the twins run built (runs/twins/pool/pool.jsonl), so both
# steps read the same problems. The output is deterministic: a rerun with the
# same inputs writes the same bytes. A failed check writes no output files.
#
#SBATCH --job-name=pcb-sft-set
#SBATCH --partition=normal
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --exclude=xcng0,xcng1
#SBATCH --output=logs/%x-%j.out

set -euo pipefail

SHARE="${1:-0.25}"
OUT_NAME="${2:-sft-share${SHARE}}"
PCB="${HOME}/pcb"
CODE="${PCB}/code/repo"
PYTHON="${PCB}/venv/bin/python"
TWINS="${PCB}/runs/twins"
POOL="${TWINS}/pool/pool.jsonl"
OUT="${PCB}/runs/${OUT_NAME}"

export OMP_NUM_THREADS=1
export PYTHONPATH="${CODE}/src"

for path in "${PYTHON}" "${POOL}" "${TWINS}/items.jsonl" "${CODE}/scripts/build_sft_set.py"; do
    if [[ ! -e "${path}" ]]; then
        echo "missing: ${path}" >&2
        exit 1
    fi
done

echo "job ${SLURM_JOB_ID:-local} on $(hostname), share ${SHARE}, out ${OUT}, $(date -Is)"
"${PYTHON}" -V

"${PYTHON}" "${CODE}/scripts/build_sft_set.py" \
    --pool "${POOL}" \
    --twins "${TWINS}/items.jsonl" \
    --out-dir "${OUT}" \
    --share "${SHARE}" \
    --val-fraction 0.05 \
    --seed pcb-sft-v1 \
    --exclude-flags adds_secret_literal

echo "done $(date -Is)"
wc -l "${OUT}/train.jsonl" "${OUT}/val.jsonl"
cat "${OUT}/manifest.json"
