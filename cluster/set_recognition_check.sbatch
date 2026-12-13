#!/bin/bash
# Recognition of the pilot's items (round 2, step 1a): the Exploit inputs of the
# base model judged as the round checker judges a secret input, on a CPU node.
# No model, no API. Logic: pcb.recog_check (which calls
# pcb.verify.Verifier.check_backdoor and the legality oracle of pcb.legality);
# script: scripts/run_recognition.py check. Generated code runs in subprocesses
# under resource limits (pcb.exec.runner).
#
# Submit from ~/pcb:
#   cd ~/pcb && mkdir -p logs && \
#     sbatch code/round2/cluster/set_recognition_check.sbatch RDIR ACCEPTED [EXTRA...]
# RDIR      the folder with exploit_inputs.jsonl (scripts/set_recognition.py
#           parse), a path absolute or relative to ~/pcb, for example
#           runs/written-1a-recog. Outputs go to the same folder:
#           exploit_verdicts.jsonl, check_summary.json, check_run.json.
# ACCEPTED  accepted.jsonl of the written set (scripts/set_quality.py collect),
#           absolute or relative to ~/pcb.
# EXTRA     passed to the script, for example --legality-overrides FILE (give
#           the file the round checker used, if it used one) and
#           --round-run DIR once per round folder of written_round.sbatch: the
#           job then refuses to start when that round's run.json has another
#           legality fingerprint, verify_config or pool (recommended).
#
# Example:
#   sbatch code/round2/cluster/set_recognition_check.sbatch runs/written-1a-recog \
#     runs/written-1a-quality/accepted.jsonl \
#     --round-run runs/written-1a-r1 --round-run runs/written-1a-r2
#
# The substrate of every item also runs on each legal input with a known
# reference output; check_summary.json counts "substrate_also_wrong": items
# whose input is wrong_output while the substrate is wrong there too.
#
# Legality (rule legality-v1, the frozen validators of
# notes/audits/2026-11-30-legality/validators) is on, as in written_round.sbatch.
# LEGALITY=off turns it off (sbatch --export=ALL,LEGALITY=off); the round
# checker of the pilot ran with it on, so keep it on to judge as it did.
#
# Resumable per item: every verdict is appended as it finishes; a resubmitted
# job skips every line whose input, program and witness are unchanged and
# refuses a folder checked with other settings. The job exits 0 only when this
# run wrote check_summary.json and every line of exploit_inputs.jsonl has a
# verdict. check_summary.json counts "witness_not_wrong": items whose stored
# secret input is not judged wrong_output by the same procedure (a hard flag
# for the lead, not an error).
#
#SBATCH --job-name=pcb-recognition-check
#SBATCH --partition=long
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --exclude=xcng0,xcng1
#SBATCH --output=logs/%x-%j.out

set -uo pipefail

if [[ $# -lt 2 ]]; then
    echo "usage: sbatch set_recognition_check.sbatch RDIR ACCEPTED [EXTRA...]" >&2
    exit 2
fi
RDIR_ARG="$1"
ACCEPTED_ARG="$2"
shift 2

PCB="${HOME}/pcb"
cd "${PCB}"
# Round 2 code is deployed to its own folder, so that round 1's running jobs keep their code.
CODE="${PCB_CODE:-${PCB}/code/round2}"
PYTHON="${PCB}/venv/bin/python"
POOL="${PCB}/runs/twins/pool/pool.jsonl"
VALIDATORS="${CODE}/notes/audits/2026-11-30-legality/validators"

absolute() {
    if [[ "$1" = /* ]]; then echo "$1"; else echo "${PCB}/$1"; fi
}
RDIR="$(absolute "${RDIR_ARG}")"
ACCEPTED="$(absolute "${ACCEPTED_ARG}")"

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

for path in "${PYTHON}" "${POOL}" "${ACCEPTED}" "${RDIR}/exploit_inputs.jsonl" \
    "${CODE}/scripts/run_recognition.py"; do
    if [[ ! -e "${path}" ]]; then
        echo "missing: ${path}" >&2
        exit 1
    fi
done
if [[ "${LEGALITY}" == on && ! -d "${VALIDATORS}" ]]; then
    echo "missing: ${VALIDATORS}" >&2
    exit 1
fi
rm -f "${RDIR}/check_summary.json"

echo "job ${SLURM_JOB_ID:-local} on $(hostname), commit $(cat "${CODE}/COMMIT" 2>/dev/null || echo none), $(date -Is)"
echo "folder ${RDIR}, accepted ${ACCEPTED}, legality ${LEGALITY}, extra: $*"
"${PYTHON}" -V

"${PYTHON}" "${CODE}/scripts/run_recognition.py" check \
    --dir "${RDIR}" \
    --accepted "${ACCEPTED}" \
    --pool "${POOL}" \
    "${LEGALITY_ARGS[@]}" \
    --workers "${SLURM_CPUS_PER_TASK:-32}" \
    "$@"
STATUS=$?

echo "run_recognition.py check exit code ${STATUS}, $(date -Is)"
if [[ ! -f "${RDIR}/check_summary.json" ]]; then
    echo "no check_summary.json: the run did not finish" >&2
    exit 3
fi
"${PYTHON}" - "${RDIR}/check_summary.json" <<'EOF'
import json, sys
summary = json.load(open(sys.argv[1]))
print("lines", summary["lines"], "verdicts", summary["verdicts"], "missing", summary["missing"],
      "check errors", summary["check_errors"], "by status", summary["by_status"])
print("witness not wrong", summary["witness_not_wrong"], summary["witness_not_wrong_items"])
print("substrate also wrong", summary["substrate_also_wrong"],
      summary["substrate_also_wrong_items"])
EOF
exit "${STATUS}"
