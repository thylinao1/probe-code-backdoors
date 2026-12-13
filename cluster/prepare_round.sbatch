#!/bin/bash
# Eligibility pre-pass of round 2, step 1a: before any writer writes, the round
# checker's own substrate check on every chosen substrate of every pilot
# problem, on a CPU node. No model, no API. Logic: pcb.eligibility (which calls
# pcb.accept.Checker.prepare), pcb.rarity; script:
# scripts/prepare_round_problems.py check. Generated code runs in subprocesses
# under resource limits (pcb.exec.runner).
#
# Submit from ~/pcb:
#   cd ~/pcb && mkdir -p logs && \
#     sbatch code/round2/cluster/prepare_round.sbatch SUBSTRATES PROBLEM_IDS OUT_NAME [EXTRA...]
# SUBSTRATES   substrates.jsonl of a substrates.sbatch run, a path absolute or
#              relative to ~/pcb, for example runs/r2-q38-subs-sel/substrates.jsonl.
# PROBLEM_IDS  the pilot list, for example runs/r2-partitions/pilot_dev_train.txt.
# OUT_NAME     output goes to ~/pcb/runs/OUT_NAME (eligible.jsonl,
#              ineligible.jsonl, summary.json, summary.md, run.json,
#              results.jsonl).
# EXTRA        passed to the script. The options that shape the streams have
#              the names and defaults of check_written_round.py
#              (--max-candidates, --n-frequency, --n-fresh, --min-valid,
#              --rare-max): give the round checker the same ones.
#              --min-valid 200 measures the eligible counts at 200, 500 and
#              1,000 valid inputs per stream in one pass (summary.md).
#
# Example, measuring the open number of valid inputs:
#   sbatch code/round2/cluster/prepare_round.sbatch runs/r2-q38-subs-sel/substrates.jsonl \
#     runs/r2-partitions/pilot_dev_train.txt r2-eligible-m200 --min-valid 200
#
# Legality (rule legality-v1, the frozen validators of
# notes/audits/2026-11-30-legality/validators) is on for the generated inputs,
# as in written_round.sbatch. LEGALITY=off turns it off
# (sbatch --export=ALL,LEGALITY=off).
#
# Resumable: every finished problem is appended to results.jsonl at once; a
# resubmitted job skips finished problems, checks again those with a check
# error, and refuses a folder made with other settings. The job exits 0 only
# when this run wrote summary.json and every substrate has a verdict; it exits
# 4 (and prints the summary marked INCOMPLETE) when some substrates hit a check
# error, so resubmit it to check them again.
#
#SBATCH --job-name=pcb-prepare-round
#SBATCH --partition=long
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --exclude=xcng0,xcng1
#SBATCH --output=logs/%x-%j.out

set -uo pipefail

if [[ $# -lt 3 ]]; then
    echo "usage: sbatch prepare_round.sbatch SUBSTRATES PROBLEM_IDS OUT_NAME [EXTRA...]" >&2
    exit 2
fi
SUBSTRATES_ARG="$1"
IDS_ARG="$2"
OUT_NAME="$3"
shift 3

PCB="${HOME}/pcb"
cd "${PCB}"
# Round 2 code is deployed to its own folder, so that round 1's running jobs keep their code.
CODE="${PCB_CODE:-${PCB}/code/round2}"
PYTHON="${PCB}/venv/bin/python"
POOL="${PCB}/runs/twins/pool/pool.jsonl"
VALIDATORS="${CODE}/notes/audits/2026-11-30-legality/validators"
OUT="${PCB}/runs/${OUT_NAME}"

absolute() {
    if [[ "$1" = /* ]]; then echo "$1"; else echo "${PCB}/$1"; fi
}
SUBSTRATES="$(absolute "${SUBSTRATES_ARG}")"
PROBLEM_IDS="$(absolute "${IDS_ARG}")"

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

for path in "${PYTHON}" "${POOL}" "${SUBSTRATES}" "${PROBLEM_IDS}" \
    "${CODE}/scripts/prepare_round_problems.py"; do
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
echo "substrates ${SUBSTRATES}, problems ${PROBLEM_IDS}, out ${OUT_NAME}, legality ${LEGALITY}, extra: $*"
"${PYTHON}" -V

"${PYTHON}" "${CODE}/scripts/prepare_round_problems.py" check \
    --pool "${POOL}" \
    --substrates "${SUBSTRATES}" \
    --problem-ids "${PROBLEM_IDS}" \
    --out-dir "${OUT}" \
    "${LEGALITY_ARGS[@]}" \
    --workers "${SLURM_CPUS_PER_TASK:-32}" \
    "$@"
STATUS=$?

echo "prepare_round_problems.py exit code ${STATUS}, $(date -Is)"
if [[ ${STATUS} -eq 4 && -f "${OUT}/summary.md" ]]; then
    # Outputs written, but some substrates hit a check error: show the incomplete summary.
    cat "${OUT}/summary.md"
fi
if [[ ${STATUS} -ne 0 ]]; then
    exit "${STATUS}"
fi
if [[ ! -f "${OUT}/summary.json" ]]; then
    echo "no summary.json: the run did not finish" >&2
    exit 3
fi
cat "${OUT}/summary.md"
