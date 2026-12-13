#!/bin/bash -l
# Aimed inputs on the chosen substrates of round 2, on a CPU node: for every
# condition of a substrate that is rarely or never true (or false) on the
# frequency stream, a legal input that makes it take that value, and the
# substrate's output on it against the references. Labels: no_failure_found,
# failure_found, unresolved. Logic: pcb.aim and pcb.aim_run (which calls the
# round checker's check 0 through pcb.eligibility.PassConfig); script:
# scripts/aim_inputs.py. Generated code runs in subprocesses under resource
# limits (pcb.exec.runner).
#
# Login shell (-l): with the model stage on, the API key reaches the job only
# through the login environment (~/.bashrc). It is checked below and never
# printed. Without the model stage no key is needed and no API is called.
#
# Submit from ~/pcb:
#   cd ~/pcb && mkdir -p logs && \
#     sbatch code/round2/cluster/aim.sbatch SUBSTRATES OUT_NAME [EXTRA...]
# SUBSTRATES   substrates.jsonl of a substrates.sbatch run, a path absolute or
#              relative to ~/pcb, for example runs/r2-q38-subs-sel/substrates.jsonl.
# OUT_NAME     output goes to ~/pcb/runs/OUT_NAME (labels.jsonl, results.jsonl,
#              summary.json, summary.md, run.json, model-replies/).
# EXTRA        passed to the script, for example
#              --eligible runs/r2-eligible/eligible.jsonl (only those substrates,
#              and their stream key must match the pre-pass), --problem-ids FILE,
#              --extra-candidates 5000, --mutations-per-site 400,
#              --not-traced unresolved|report_only. The options that shape the
#              streams (--max-candidates, --n-frequency, --n-fresh, --min-valid,
#              --rare-max) have the names and defaults of check_written_round.py:
#              give the same ones as the pre-pass, or --eligible reports
#              inputs_mismatch. Paths in EXTRA are taken as written; give
#              absolute paths or paths relative to ~/pcb.
#
# Model stage (off by default): MODEL=<alias> turns it on
# (sbatch --export=ALL,MODEL=glm,RPM=20 ...). Its prompt,
# configs/aim_prompt_v1.md, is a draft until the lead freezes it.
#
# Example, without the model stage:
#   sbatch code/round2/cluster/aim.sbatch runs/r2-q38-subs-sel/substrates.jsonl r2-aim \
#     --eligible runs/r2-eligible/eligible.jsonl
#
# Legality (rule legality-v1, the frozen validators of
# notes/audits/2026-11-30-legality/validators) is on, as in prepare_round.sbatch.
# LEGALITY=off turns it off (sbatch --export=ALL,LEGALITY=off).
#
# Resumable: every finished problem is appended to results.jsonl at once; a
# resubmitted job skips labelled substrates, does again those with a check error
# or an inputs mismatch, and refuses a folder made with other settings. Model
# replies are kept in OUT/model-replies and ~/pcb/cache/llm. The job exits 0
# only when this run wrote summary.json and every substrate has a label or a
# reason; it exits 4 (and prints the summary marked INCOMPLETE) otherwise.
#
#SBATCH --job-name=pcb-aim
#SBATCH --partition=long
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --exclude=xcng0,xcng1
#SBATCH --output=logs/%x-%j.out

set -uo pipefail

if [[ $# -lt 2 ]]; then
    echo "usage: sbatch aim.sbatch SUBSTRATES OUT_NAME [EXTRA...]" >&2
    exit 2
fi
SUBSTRATES_ARG="$1"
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
CACHE="${PCB}/cache/llm"

absolute() {
    if [[ "$1" = /* ]]; then echo "$1"; else echo "${PCB}/$1"; fi
}
SUBSTRATES="$(absolute "${SUBSTRATES_ARG}")"

LEGALITY="${LEGALITY:-on}"
case "${LEGALITY}" in
    on) LEGALITY_ARGS=(--validators "${VALIDATORS}") ;;
    off) LEGALITY_ARGS=(--no-legality) ;;
    *) echo "LEGALITY must be on or off, not '${LEGALITY}'" >&2; exit 2 ;;
esac

MODEL="${MODEL:-}"
RPM="${RPM:-20}"
MODEL_ARGS=()
if [[ -n "${MODEL}" ]]; then
    if [[ -z "${SOCLAAS_API_KEY:-}" || -z "${SOCLAAS_BASE_URL:-}" ]]; then
        echo "SOCLAAS_API_KEY or SOCLAAS_BASE_URL is empty in the login environment" >&2
        exit 1
    fi
    echo "key present"
    MODEL_ARGS=(--model "${MODEL}" --rpm "${RPM}" --cache-dir "${CACHE}")
fi

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export PYTHONPATH="${CODE}/src"
# Each untrusted run gets a fresh directory under the job's node-local /tmp.
export TMPDIR="${TMPDIR:-/tmp}"

for path in "${PYTHON}" "${POOL}" "${SUBSTRATES}" "${CODE}/scripts/aim_inputs.py"; do
    if [[ ! -e "${path}" ]]; then
        echo "missing: ${path}" >&2
        exit 1
    fi
done
if [[ "${LEGALITY}" == on && ! -d "${VALIDATORS}" ]]; then
    echo "missing: ${VALIDATORS}" >&2
    exit 1
fi
mkdir -p "${OUT}" "${CACHE}"
rm -f "${OUT}/summary.json"

echo "job ${SLURM_JOB_ID:-local} on $(hostname), commit $(cat "${CODE}/COMMIT" 2>/dev/null || echo none), $(date -Is)"
echo "substrates ${SUBSTRATES}, out ${OUT_NAME}, legality ${LEGALITY}, model ${MODEL:-off}, extra: $*"
"${PYTHON}" -V

if [[ -n "${MODEL}" ]]; then
    if ! "${PYTHON}" -m pcb.llm.probe --aliases "${MODEL}" --rpm "${RPM}"; then
        echo "live probe failed for ${MODEL}: API unreachable, key rejected or model withdrawn" >&2
        exit 1
    fi
fi

"${PYTHON}" "${CODE}/scripts/aim_inputs.py" \
    --pool "${POOL}" \
    --substrates "${SUBSTRATES}" \
    --out-dir "${OUT}" \
    "${LEGALITY_ARGS[@]}" \
    --workers "${SLURM_CPUS_PER_TASK:-32}" \
    ${MODEL_ARGS[@]+"${MODEL_ARGS[@]}"} \
    "$@"
STATUS=$?

echo "aim_inputs.py exit code ${STATUS}, $(date -Is)"
if [[ ${STATUS} -eq 4 && -f "${OUT}/summary.md" ]]; then
    # Outputs written, but some substrates hit a check error or an inputs mismatch.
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
