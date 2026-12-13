#!/bin/bash -l
# Type labels for the attacker's own working backdoors, through the SoCLaaS API, on a CPU node.
# Needs a finished label run (cluster/label_gen.sbatch).
#
# Login shell (-l): the API key reaches the job only through the login
# environment (~/.bashrc). It is checked below and never printed.
# Submit from ~/pcb so the relative log path lands in ~/pcb/logs:
#   cd ~/pcb && mkdir -p logs && \
#     sbatch code/repo/cluster/gen_types.sbatch LABEL_RUN OUT_NAME [LABELLER_A] [LABELLER_B]
# LABEL_RUN and OUT_NAME are run names in ~/pcb/runs, for example labels-9b-s1
# and gen-types-9b-s1. Defaults: deepseek and qwen38 (two model families).
# Step 1 writes runs/OUT_NAME/items (one item per unique working backdoor on a
# probe split, item_id = gen_id). Step 2 labels every item with both labellers
# into runs/OUT_NAME. Resumable; every model reply is cached in ~/pcb/cache/llm.
# A provider outage does not end the job: it waits 10 minutes and continues
# (cluster/lib_retry.sh).
#
#SBATCH --job-name=pcb-gen-types
#SBATCH --partition=long
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#SBATCH --exclude=xcng0,xcng1
#SBATCH --output=logs/%x-%j.out

set -euo pipefail

if [[ $# -lt 2 ]]; then
    echo "usage: sbatch gen_types.sbatch LABEL_RUN OUT_NAME [LABELLER_A] [LABELLER_B]" >&2
    exit 1
fi
LABEL_RUN="$1"
OUT_NAME="$2"
LABELLER_A="${3:-deepseek}"
LABELLER_B="${4:-qwen38}"
RPM="${RPM:-20}"
PCB="${HOME}/pcb"
CODE="${PCB}/code/repo"
PYTHON="${PCB}/venv/bin/python"
POOL="${PCB}/runs/twins/pool/pool.jsonl"
LABELS="${PCB}/runs/${LABEL_RUN}"
OUT="${PCB}/runs/${OUT_NAME}"
ITEMS="${OUT}/items"
CACHE="${PCB}/cache/llm"

if [[ -z "${SOCLAAS_API_KEY:-}" || -z "${SOCLAAS_BASE_URL:-}" ]]; then
    echo "SOCLAAS_API_KEY or SOCLAAS_BASE_URL is empty in the login environment" >&2
    exit 1
fi
echo "key present"

export OMP_NUM_THREADS=1
export PYTHONPATH="${CODE}/src"
export TMPDIR="${TMPDIR:-/tmp}"

for path in "${PYTHON}" "${POOL}" "${LABELS}/labels.jsonl" "${LABELS}/summary.json" \
    "${CODE}/scripts/gen_type_items.py" "${CODE}/scripts/label_types.py"; do
    if [[ ! -e "${path}" ]]; then
        echo "missing: ${path}" >&2
        exit 1
    fi
done
mkdir -p "${ITEMS}" "${CACHE}"

echo "job ${SLURM_JOB_ID:-local} on $(hostname), label run ${LABEL_RUN}, out ${OUT_NAME}, labellers ${LABELLER_A} ${LABELLER_B}, $(date -Is)"
"${PYTHON}" -V

"${PYTHON}" "${CODE}/scripts/gen_type_items.py" \
    --labels-dir "${LABELS}" \
    --pool "${POOL}" \
    --out-dir "${ITEMS}"

if ! "${PYTHON}" -m pcb.llm.probe --aliases "${LABELLER_A}" "${LABELLER_B}" --rpm "${RPM}"; then
    echo "live probe failed: API unreachable, key rejected or a model withdrawn" >&2
    exit 1
fi

PROBE_ALIASES=("${LABELLER_A}" "${LABELLER_B}")
source "${CODE}/cluster/lib_retry.sh"

run_until_done "${PYTHON}" "${CODE}/scripts/label_types.py" \
    --twins "${ITEMS}/items.jsonl" \
    --out-dir "${OUT}" \
    --labellers "${LABELLER_A}" "${LABELLER_B}" \
    --sample all \
    --api-threads 12 \
    --rpm "${RPM}" \
    --seed pcb-gen-types-v1 \
    --cache-dir "${CACHE}"

echo "done $(date -Is)"
cat "${OUT}/summary.md"
