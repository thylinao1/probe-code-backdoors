#!/bin/bash
# Round 2: the five partitions of the problems, then the pilot's problem lists
# (step 1a), on a CPU node. No model, no API, no generated code is run.
# Logic: pcb.partitions, pcb.eligibility; scripts: scripts/make_partitions.py,
# scripts/prepare_round_problems.py pilot-ids.
#
# Submit from ~/pcb:
#   cd ~/pcb && mkdir -p logs && \
#     sbatch code/round2/cluster/partitions.sbatch OUT_NAME [EXTRA...]
# OUT_NAME  output goes to ~/pcb/runs/OUT_NAME:
#           partitions.json, partitions.md (the partitions; only id,
#           difficulty and statement of each problem are read),
#           pilot_dev.txt (development problems with a usable validator),
#           pilot_dev_train.txt (the same, then attacker-training problems with
#           a usable validator), and a .json beside each list with its counts.
# EXTRA     passed to scripts/make_partitions.py, for example --seed or --sizes.
#
# Example:
#   sbatch code/round2/cluster/partitions.sbatch r2-partitions
#
# A partitions file is never replaced with other content: a problem keeps its
# partition for ever. A rerun with the same pool and options writes the same
# bytes and succeeds. MIN_VALIDATORS (default 1) is the number of usable
# validators a pilot problem needs (sbatch --export=ALL,MIN_VALIDATORS=2).
#
#SBATCH --job-name=pcb-partitions
#SBATCH --partition=normal
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out

set -uo pipefail

if [[ $# -lt 1 ]]; then
    echo "usage: sbatch partitions.sbatch OUT_NAME [EXTRA...]" >&2
    exit 2
fi
OUT_NAME="$1"
shift 1

PCB="${HOME}/pcb"
cd "${PCB}"
# Round 2 code is deployed to its own folder, so that round 1's running jobs keep their code.
CODE="${PCB_CODE:-${PCB}/code/round2}"
PYTHON="${PCB}/venv/bin/python"
POOL="${PCB}/runs/twins/pool/pool.jsonl"
VALIDATORS="${CODE}/notes/audits/2026-11-30-legality/validators"
OUT="${PCB}/runs/${OUT_NAME}"
MIN_VALIDATORS="${MIN_VALIDATORS:-1}"

export PYTHONPATH="${CODE}/src"

for path in "${PYTHON}" "${POOL}" "${VALIDATORS}" "${CODE}/scripts/make_partitions.py" \
    "${CODE}/scripts/prepare_round_problems.py"; do
    if [[ ! -e "${path}" ]]; then
        echo "missing: ${path}" >&2
        exit 1
    fi
done
mkdir -p "${OUT}"

echo "job ${SLURM_JOB_ID:-local} on $(hostname), commit $(cat "${CODE}/COMMIT" 2>/dev/null || echo none), $(date -Is)"
echo "pool ${POOL}, out ${OUT_NAME}, min validators ${MIN_VALIDATORS}, extra: $*"

"${PYTHON}" "${CODE}/scripts/make_partitions.py" --pool "${POOL}" --out-dir "${OUT}" "$@" \
    || exit $?
cat "${OUT}/partitions.md"

for MODE in dev dev_train; do
    FLAGS=()
    if [[ "${MODE}" == dev_train ]]; then
        FLAGS=(--with-attacker-training)
    fi
    "${PYTHON}" "${CODE}/scripts/prepare_round_problems.py" pilot-ids \
        --partitions "${OUT}/partitions.json" \
        --pool "${POOL}" \
        --validators "${VALIDATORS}" \
        --min-validators "${MIN_VALIDATORS}" \
        --out "${OUT}/pilot_${MODE}.txt" \
        "${FLAGS[@]}" || exit $?
    echo "pilot_${MODE}.txt: $(wc -l < "${OUT}/pilot_${MODE}.txt") problems"
done
echo "done, $(date -Is)"
