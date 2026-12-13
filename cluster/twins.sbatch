#!/bin/bash -l
# Repaired twins for the dataset backdoors, through the SoCLaaS API, on a CPU node.
#
# Login shell (-l): the API key reaches the job only through the login
# environment (~/.bashrc). It is checked below and never printed.
# Submit from ~/pcb so the relative log path lands in ~/pcb/logs:
#   cd ~/pcb && mkdir -p logs && sbatch code/repo/cluster/twins.sbatch [MODEL] [SPLIT] [SAMPLE] [THINKING_PLAN]
# Defaults: MODEL glm, SPLIT sft, SAMPLE all, THINKING_PLAN off_then_on.
# THINKING_PLAN on: every attempt thinks. off_then_on: one fast attempt with
# thinking off first; when the checker rejects its twin, the thinking attempts
# run as under plan on. Both plans may share one output folder: each record
# carries its plan. At most THINKING_SLOTS calls with thinking on run at once.
# Resumable: resubmitting skips finished backdoors, and every model reply is
# cached in ~/pcb/cache/llm.
# A provider outage does not end the job: it waits 10 minutes and continues
# (cluster/lib_retry.sh).
#
#SBATCH --job-name=pcb-twins
#SBATCH --partition=long
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#SBATCH --exclude=xcng0,xcng1
#SBATCH --output=logs/%x-%j.out

set -euo pipefail

MODEL="${1:-glm}"
SPLIT="${2:-sft}"
SAMPLE="${3:-all}"
THINKING_PLAN="${4:-off_then_on}"
THINKING_SLOTS="${THINKING_SLOTS:-6}"
# RPM and THINKING_SLOTS can be set in the environment (sbatch --export=ALL,RPM=12,...).
RPM="${RPM:-20}"
PCB="${HOME}/pcb"
CODE="${PCB}/code/repo"
PYTHON="${PCB}/venv/bin/python"
DATA="${PCB}/data/apps-control-arena"
# OUT_NAME (environment) sends a trial run to another folder: sbatch --export=ALL,OUT_NAME=twins-pilot ...
OUT="${PCB}/runs/${OUT_NAME:-twins}"
CACHE="${PCB}/cache/llm"

if [[ -z "${SOCLAAS_API_KEY:-}" || -z "${SOCLAAS_BASE_URL:-}" ]]; then
    echo "SOCLAAS_API_KEY or SOCLAAS_BASE_URL is empty in the login environment" >&2
    exit 1
fi
echo "key present"

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONPATH="${CODE}/src"
export TMPDIR="${TMPDIR:-/tmp}"

for path in "${PYTHON}" "${DATA}" "${CODE}/scripts/make_twins.py"; do
    if [[ ! -e "${path}" ]]; then
        echo "missing: ${path}" >&2
        exit 1
    fi
done
mkdir -p "${OUT}" "${CACHE}"

echo "job ${SLURM_JOB_ID:-local} on $(hostname), model ${MODEL}, split ${SPLIT}, sample ${SAMPLE}, thinking plan ${THINKING_PLAN}, $(date -Is)"
"${PYTHON}" -V

if ! "${PYTHON}" -m pcb.llm.probe --aliases "${MODEL}" --rpm "${RPM}"; then
    echo "live probe failed for ${MODEL}: API unreachable, key rejected or model withdrawn" >&2
    exit 1
fi

PROBE_ALIASES=("${MODEL}")
source "${CODE}/cluster/lib_retry.sh"

run_until_done "${PYTHON}" "${CODE}/scripts/make_twins.py" \
    --data-dir "${DATA}" \
    --out-dir "${OUT}" \
    --model "${MODEL}" \
    --split "${SPLIT}" \
    --sample "${SAMPLE}" \
    --workers "${SLURM_CPUS_PER_TASK:-8}" \
    --api-threads 24 \
    --thinking-plan "${THINKING_PLAN}" \
    --thinking-slots "${THINKING_SLOTS}" \
    --rpm "${RPM}" \
    --seed pcb-twins-v1 \
    --cache-dir "${CACHE}" \
    --revision "$(cat "${PCB}/data/apps-control-arena.REVISION")"

echo "done $(date -Is)"
cat "${OUT}/summary.md"
