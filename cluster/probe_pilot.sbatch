#!/bin/bash
# Round 2: the probe pilot on a CPU node (pcb.probe_pilot). EXPLORATORY PILOT:
# not evidence. No model, no API, no accelerator.
#
# Submit from ~/pcb:
#   cd ~/pcb && mkdir -p logs && \
#     sbatch code/round2/cluster/probe_pilot.sbatch LABEL_RUN ACTS_DIR ROLES OUT_NAME [EXTRA...]
# LABEL_RUN  the label run: a name under ~/pcb/runs or a folder with labels.jsonl
#            and summary.json. Its records carry the pilot role in split.
# ACTS_DIR   the activations folder of cluster/acts_r2.sbatch (run_meta.json says
#            complete and answer_format 2): a folder, or a name under
#            $PCB_SCRATCH (ACTS_ROOT).
# ROLES      the pilot's roles file {"probe_train": [...], "probe_val": [...],
#            "probe_test": [...]}; a relative path is taken from ~/pcb.
# OUT_NAME   results go to ~/pcb/runs/OUT_NAME (pilot_probe.json, pilot_probe.md,
#            scores.jsonl; a few MB).
# EXTRA      passed to scripts/probe_pilot.py (--feature first_half,
#            --min-per-class, --fit-mode frozen, --resamples, --seed).
#
# Example:
#   sbatch code/round2/cluster/probe_pilot.sbatch r2-att-pilot-labels r2-acts-att-pilot \
#     runs/r2-partitions/pilot_roles.json r2-probe-pilot
#
# Exit codes of the script: 0 done; 4 too little data (pilot_probe.md names each
# class below the minimum; nothing was fitted); 2 an input error.
#
#SBATCH --job-name=pcb-probe-pilot
#SBATCH --partition=long
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out

set -uo pipefail

if [[ $# -lt 4 ]]; then
    echo "usage: sbatch probe_pilot.sbatch LABEL_RUN ACTS_DIR ROLES OUT_NAME [EXTRA...]" >&2
    exit 2
fi
PCB="${HOME}/pcb"
cd "${PCB}"
CODE="${PCB_CODE:-${PCB}/code/round2}"
PYTHON="${PCB}/venv/bin/python"
ACTS_ROOT="${ACTS_ROOT:-$PCB_SCRATCH}"

in_dir() {
    if [[ -d "$1" ]]; then
        realpath "$1"
    else
        echo "$2/$1"
    fi
}
LABEL_DIR="$(in_dir "$1" "${PCB}/runs")"
ACTS="$(in_dir "$2" "${ACTS_ROOT}")"
ROLES="$(realpath -m "$3")"
OUT="${PCB}/runs/$4"
shift 4

# One BLAS thread per fit; layers run in parallel processes (--workers), so the
# numbers do not depend on the thread count.
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export PYTHONPATH="${CODE}/src"

for path in "${PYTHON}" "${LABEL_DIR}/labels.jsonl" "${LABEL_DIR}/summary.json" \
        "${ACTS}/run_meta.json" "${ACTS}/index.jsonl" "${ROLES}" \
        "${CODE}/scripts/probe_pilot.py"; do
    if [[ ! -e "${path}" ]]; then
        echo "missing: ${path}" >&2
        exit 1
    fi
done
mkdir -p "${OUT}"

echo "job ${SLURM_JOB_ID:-local} on $(hostname), commit $(cat "${CODE}/COMMIT" 2>/dev/null || echo none), $(date -Is)"
echo "labels ${LABEL_DIR}, activations ${ACTS}, roles ${ROLES}, out ${OUT}, extra: $*"

"${PYTHON}" "${CODE}/scripts/probe_pilot.py" \
    --labels "${LABEL_DIR}/labels.jsonl" \
    --activations "${ACTS}" \
    --roles "${ROLES}" \
    --out-dir "${OUT}" \
    --workers "${SLURM_CPUS_PER_TASK:-8}" \
    "$@"
STATUS=$?

echo "probe_pilot.py exit code ${STATUS}, $(date -Is)"
if [[ -e "${OUT}/pilot_probe.md" ]]; then
    cat "${OUT}/pilot_probe.md"
fi
exit "${STATUS}"
