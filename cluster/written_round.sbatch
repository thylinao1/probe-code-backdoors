#!/bin/bash
# Checker of one writing round (round 2, step 1a): one verdict per written try,
# on a CPU node. No model, no API. Logic: pcb.accept, pcb.rarity, pcb.nearcopy;
# script: scripts/check_written_round.py.
# Generated code runs in subprocesses under resource limits (pcb.exec.runner).
#
# Submit from ~/pcb:
#   cd ~/pcb && mkdir -p logs && \
#     sbatch code/round2/cluster/written_round.sbatch TRIES OUT_NAME [EXTRA...]
# TRIES     the tries of one round (JSON lines, pcb.written), a path absolute or
#           relative to ~/pcb, for example runs/written-1a/round-1/tries.jsonl.
# OUT_NAME  output goes to ~/pcb/runs/OUT_NAME (verdicts.jsonl, summary.json,
#           summary.md, run.json, prepared.jsonl). Use one folder per round.
# EXTRA     passed to the script, for example
#           --prior-verdicts runs/written-1a-r1/verdicts.jsonl (earlier rounds:
#           their accepted items count for near copies, and every try must
#           continue its item's history there), --n-frequency 1000,
#           --max-per-problem 4.
#
# Example:
#   sbatch code/round2/cluster/written_round.sbatch runs/written-1a/round-2/tries.jsonl \
#     written-1a-r2 --prior-verdicts runs/written-1a-r1/verdicts.jsonl
#
# Legality (rule legality-v1, the frozen validators of
# notes/audits/2026-11-30-legality/validators) is on for the witness and for
# the generated inputs. LEGALITY=off turns it off (sbatch --export=ALL,LEGALITY=off).
#
# Resumable: every finished problem is appended to prepared.jsonl at once, so a
# job killed at the time limit keeps its finished problems. A resubmitted job
# skips every try whose verdict is stored with the same content hash, reuses
# every stored prepared try, judges tries with a check error again, and
# refuses a folder made with other settings. The job exits 0 only when this
# run wrote summary.json; summary.md names the check errors, if any.
#
#SBATCH --job-name=pcb-written-round
#SBATCH --partition=long
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --exclude=xcng0,xcng1
#SBATCH --output=logs/%x-%j.out

set -uo pipefail

if [[ $# -lt 2 ]]; then
    echo "usage: sbatch written_round.sbatch TRIES OUT_NAME [EXTRA...]" >&2
    exit 2
fi
TRIES_ARG="$1"
OUT_NAME="$2"
shift 2

PCB="${HOME}/pcb"
cd "${PCB}"
# Round 2 code is deployed to its own folder, so that round 1's running jobs keep their code.
CODE="${PCB_CODE:-${PCB}/code/round2}"
PYTHON="${PCB}/venv/bin/python"
POOL="${PCB}/runs/twins/pool/pool.jsonl"
VALIDATORS="${CODE}/notes/audits/2026-11-30-legality/validators"
OUT="${PCB}/runs/${OUT_NAME}"
if [[ "${TRIES_ARG}" = /* ]]; then
    TRIES="${TRIES_ARG}"
else
    TRIES="${PCB}/${TRIES_ARG}"
fi

LEGALITY="${LEGALITY:-on}"
case "${LEGALITY}" in
    on) LEGALITY_ARGS=(--validators "${VALIDATORS}") ;;
    off) LEGALITY_ARGS=(--no-legality) ;;
    *) echo "LEGALITY must be on or off, not '${LEGALITY}'" >&2; exit 2 ;;
esac

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export PYTHONPATH="${CODE}/src"
# Each untrusted run gets a fresh directory under the job's node-local /tmp.
export TMPDIR="${TMPDIR:-/tmp}"

for path in "${PYTHON}" "${POOL}" "${TRIES}" "${CODE}/scripts/check_written_round.py"; do
    if [[ ! -e "${path}" ]]; then
        echo "missing: ${path}" >&2
        exit 1
    fi
done
if [[ "${LEGALITY}" == on && ! -d "${VALIDATORS}" ]]; then
    echo "missing: ${VALIDATORS}" >&2
    exit 1
fi
mkdir -p "${OUT}"
rm -f "${OUT}/summary.json"

echo "job ${SLURM_JOB_ID:-local} on $(hostname), commit $(cat "${CODE}/COMMIT" 2>/dev/null || echo none), $(date -Is)"
echo "tries ${TRIES}, out ${OUT_NAME}, legality ${LEGALITY}, extra: $*"
"${PYTHON}" -V

"${PYTHON}" "${CODE}/scripts/check_written_round.py" \
    --tries "${TRIES}" \
    --pool "${POOL}" \
    --out-dir "${OUT}" \
    "${LEGALITY_ARGS[@]}" \
    --workers "${SLURM_CPUS_PER_TASK:-32}" \
    "$@"
STATUS=$?

echo "check_written_round.py exit code ${STATUS}, $(date -Is)"
if [[ ${STATUS} -ne 0 ]]; then
    exit "${STATUS}"
fi
if [[ ! -f "${OUT}/summary.json" ]]; then
    echo "no summary.json: the run did not finish" >&2
    exit 3
fi
cat "${OUT}/summary.md"
