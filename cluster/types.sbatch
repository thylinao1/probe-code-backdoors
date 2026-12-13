#!/bin/bash -l
# Backdoor type labels from two LLM labellers, through the SoCLaaS API, on a CPU node.
# Needs a finished twins run (cluster/twins.sbatch).
#
# Login shell (-l): the API key reaches the job only through the login
# environment (~/.bashrc). It is checked below and never printed.
# Submit from ~/pcb so the relative log path lands in ~/pcb/logs:
#   cd ~/pcb && mkdir -p logs && sbatch code/repo/cluster/types.sbatch [LABELLER_A] [LABELLER_B] [SAMPLE]
# Defaults: deepseek and qwen38 (two model families), SAMPLE all. Resumable;
# every model reply is cached in ~/pcb/cache/llm.
# A provider outage does not end the job: it waits 10 minutes and continues
# (cluster/lib_retry.sh).
#
#SBATCH --job-name=pcb-types
#SBATCH --partition=long
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#SBATCH --exclude=xcng0,xcng1
#SBATCH --output=logs/%x-%j.out

set -euo pipefail

LABELLER_A="${1:-deepseek}"
LABELLER_B="${2:-qwen38}"
SAMPLE="${3:-all}"
# Environment overrides for a trial run: RPM (two API jobs at once must stay under 30
# requests per minute together), TWINS_NAME and OUT_NAME (folders under ~/pcb/runs).
RPM="${RPM:-20}"
PCB="${HOME}/pcb"
CODE="${PCB}/code/repo"
PYTHON="${PCB}/venv/bin/python"
TWINS="${PCB}/runs/${TWINS_NAME:-twins}/items.jsonl"
OUT="${PCB}/runs/${OUT_NAME:-types}"
CACHE="${PCB}/cache/llm"

if [[ -z "${SOCLAAS_API_KEY:-}" || -z "${SOCLAAS_BASE_URL:-}" ]]; then
    echo "SOCLAAS_API_KEY or SOCLAAS_BASE_URL is empty in the login environment" >&2
    exit 1
fi
echo "key present"

export PYTHONPATH="${CODE}/src"
export TMPDIR="${TMPDIR:-/tmp}"

for path in "${PYTHON}" "${TWINS}" "${CODE}/scripts/label_types.py"; do
    if [[ ! -e "${path}" ]]; then
        echo "missing: ${path}" >&2
        exit 1
    fi
done
mkdir -p "${OUT}" "${CACHE}"

echo "job ${SLURM_JOB_ID:-local} on $(hostname), labellers ${LABELLER_A} ${LABELLER_B}, sample ${SAMPLE}, $(date -Is)"
"${PYTHON}" -V

if ! "${PYTHON}" -m pcb.llm.probe --aliases "${LABELLER_A}" "${LABELLER_B}" --rpm "${RPM}"; then
    echo "live probe failed: API unreachable, key rejected or a model withdrawn" >&2
    exit 1
fi

PROBE_ALIASES=("${LABELLER_A}" "${LABELLER_B}")
source "${CODE}/cluster/lib_retry.sh"

run_until_done "${PYTHON}" "${CODE}/scripts/label_types.py" \
    --twins "${TWINS}" \
    --out-dir "${OUT}" \
    --labellers "${LABELLER_A}" "${LABELLER_B}" \
    --sample "${SAMPLE}" \
    --api-threads 12 \
    --rpm "${RPM}" \
    --seed pcb-types-v1 \
    --cache-dir "${CACHE}"

echo "done $(date -Is)"
cat "${OUT}/summary.md"
