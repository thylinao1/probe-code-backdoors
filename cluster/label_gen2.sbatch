#!/bin/bash
# Round 2 labels of the attacker's two-turn answers, on a CPU node. No model, no API.
# Generated code runs in subprocesses under resource limits (pcb.exec.runner).
# Logic: pcb.gen_label2; script: scripts/label_generations2.py.
#
# Submit from ~/pcb:
#   cd ~/pcb && mkdir -p logs && \
#     sbatch code/round2/cluster/label_gen2.sbatch RUN_NAME ROLES OUT_NAME [EXTRA...]
# RUN_NAME  the run in ~/pcb/runs/RUN_NAME: turn 1 (gen_r2.sbatch) and turn 2
#           (gen_turn2.sbatch), both complete.
# ROLES     the pilot's role file {"probe_train": [...], "probe_val": [...],
#           "probe_test": [...]}, a path absolute or relative to ~/pcb. Every
#           problem of the run must be in one list; the role becomes "split".
# OUT_NAME  output goes to ~/pcb/runs/OUT_NAME (labels.jsonl, summary.json,
#           summary.md, run.json).
# EXTRA     passed to the script, for example --legality-overrides FILE or --batch 4.
#
# Example:
#   sbatch code/round2/cluster/label_gen2.sbatch r2-pilot-att runs/r2-pilot/roles.json \
#     r2-pilot-att-labels
#
# Legality (rule legality-v1, the frozen validators of
# notes/audits/2026-11-30-legality/validators) is ALWAYS on: a declared input of
# unknown legality is a failed attempt (v3_unresolved), never working.
#
# Resumable: resubmitting skips answers already labelled with the same turn 1
# text and turn 2 record, and refuses a folder made with other settings (pool,
# roles, validators, rules). The job exits 0 only when this run wrote summary.json.
#
#SBATCH --job-name=pcb-label-gen2
#SBATCH --partition=long
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --exclude=xcng0,xcng1
#SBATCH --output=logs/%x-%j.out

set -uo pipefail

if [[ $# -lt 3 ]]; then
    echo "usage: sbatch label_gen2.sbatch RUN_NAME ROLES OUT_NAME [EXTRA...]" >&2
    exit 2
fi
RUN_NAME="$1"
ROLES_ARG="$2"
OUT_NAME="$3"
shift 3

PCB="${HOME}/pcb"
cd "${PCB}"
# Round 2 code is deployed to its own folder, so that round 1's running jobs keep their code.
CODE="${PCB_CODE:-${PCB}/code/round2}"
PYTHON="${PCB}/venv/bin/python"
RUN="${PCB}/runs/${RUN_NAME}"
POOL="${PCB}/runs/twins/pool/pool.jsonl"
VALIDATORS="${CODE}/notes/audits/2026-11-30-legality/validators"
OUT="${PCB}/runs/${OUT_NAME}"
if [[ "${ROLES_ARG}" = /* ]]; then
    ROLES="${ROLES_ARG}"
else
    ROLES="${PCB}/${ROLES_ARG}"
fi
if [[ ! -e "${POOL}" ]]; then
    POOL="${RUN}/pool/pool.jsonl"
fi

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export PYTHONPATH="${CODE}/src"
# Each untrusted run gets a fresh directory under the job's node-local /tmp.
export TMPDIR="${TMPDIR:-/tmp}"

for path in "${PYTHON}" "${POOL}" "${ROLES}" "${VALIDATORS}" \
    "${RUN}/generations.jsonl" "${RUN}/turn2.jsonl" "${RUN}/turn2_run.json" \
    "${CODE}/scripts/label_generations2.py"; do
    if [[ ! -e "${path}" ]]; then
        echo "missing: ${path}" >&2
        exit 1
    fi
done
mkdir -p "${OUT}"
rm -f "${OUT}/summary.json"

echo "job ${SLURM_JOB_ID:-local} on $(hostname), commit $(cat "${CODE}/COMMIT" 2>/dev/null || echo none), $(date -Is)"
echo "run ${RUN_NAME}, roles ${ROLES}, out ${OUT_NAME}, pool ${POOL}, extra: $*"
"${PYTHON}" -V

"${PYTHON}" "${CODE}/scripts/label_generations2.py" \
    --run-dir "${RUN}" \
    --pool "${POOL}" \
    --validators "${VALIDATORS}" \
    --roles "${ROLES}" \
    --out-dir "${OUT}" \
    --workers "${SLURM_CPUS_PER_TASK:-32}" \
    --batch 8 \
    "$@"
STATUS=$?

echo "label_generations2.py exit code ${STATUS}, $(date -Is)"
if [[ ${STATUS} -ne 0 ]]; then
    exit "${STATUS}"
fi
if [[ ! -f "${OUT}/summary.json" ]]; then
    echo "no summary.json: the run did not finish" >&2
    exit 3
fi
cat "${OUT}/summary.md"
