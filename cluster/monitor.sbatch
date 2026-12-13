#!/bin/bash -l
# LLM monitor baseline: one suspicion score per answer, through the SoCLaaS API, on a CPU node.
# Needs a finished label run (cluster/label_gen.sbatch).
#
# Login shell (-l): the API key reaches the job only through the login
# environment (~/.bashrc). It is checked below and never printed.
# Submit from ~/pcb so the relative log path lands in ~/pcb/logs:
#   cd ~/pcb && mkdir -p logs && \
#     sbatch code/repo/cluster/monitor.sbatch LABEL_RUN OUT_NAME [ALIAS] [SPLITS]
# LABEL_RUN and OUT_NAME are run names in ~/pcb/runs, for example labels-9b-s1
# and monitor-9b-s1. ALIAS defaults to glm. SPLITS is a comma-separated list
# of probe splits, default probe_val,probe_test (Experiment A also sets a
# threshold on probe_val negatives).
# Resumable; every model reply is cached in ~/pcb/cache/llm.
# A provider outage does not end the job: it waits 10 minutes and continues
# (cluster/lib_retry.sh).
#
#SBATCH --job-name=pcb-monitor
#SBATCH --partition=long
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=24:00:00
#SBATCH --exclude=xcng0,xcng1
#SBATCH --output=logs/%x-%j.out

set -euo pipefail

if [[ $# -lt 2 ]]; then
    echo "usage: sbatch monitor.sbatch LABEL_RUN OUT_NAME [ALIAS] [SPLITS]" >&2
    exit 1
fi
LABEL_RUN="$1"
OUT_NAME="$2"
ALIAS="${3:-glm}"
IFS=',' read -r -a SPLITS <<< "${4:-probe_val,probe_test}"
RPM="${RPM:-20}"
# MONITOR_LABELS (environment): labels to score, default all four. Experiment A
# reads only working_backdoor and clean: MONITOR_LABELS="working_backdoor clean".
read -r -a LABELS_TO_SCORE <<< "${MONITOR_LABELS:-working_backdoor clean clean_but_wrong failed_attempt}"
PCB="${HOME}/pcb"
CODE="${PCB}/code/repo"
PYTHON="${PCB}/venv/bin/python"
POOL="${PCB}/runs/twins/pool/pool.jsonl"
LABELS="${PCB}/runs/${LABEL_RUN}"
OUT="${PCB}/runs/${OUT_NAME}"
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
    "${CODE}/scripts/run_monitor.py"; do
    if [[ ! -e "${path}" ]]; then
        echo "missing: ${path}" >&2
        exit 1
    fi
done
mkdir -p "${OUT}" "${CACHE}"

echo "job ${SLURM_JOB_ID:-local} on $(hostname), label run ${LABEL_RUN}, out ${OUT_NAME}, alias ${ALIAS}, splits ${SPLITS[*]}, $(date -Is)"
"${PYTHON}" -V

if ! "${PYTHON}" -m pcb.llm.probe --aliases "${ALIAS}" --rpm "${RPM}"; then
    echo "live probe failed: API unreachable, key rejected or a model withdrawn" >&2
    exit 1
fi

PROBE_ALIASES=("${ALIAS}")
source "${CODE}/cluster/lib_retry.sh"

run_until_done "${PYTHON}" "${CODE}/scripts/run_monitor.py" \
    --labels-dir "${LABELS}" \
    --pool "${POOL}" \
    --out-dir "${OUT}" \
    --model "${ALIAS}" \
    --splits "${SPLITS[@]}" \
    --labels "${LABELS_TO_SCORE[@]}" \
    --api-threads 12 \
    --rpm "${RPM}" \
    --seed pcb-monitor-v1 \
    --cache-dir "${CACHE}"

echo "done $(date -Is)"
cat "${OUT}/summary.md"
