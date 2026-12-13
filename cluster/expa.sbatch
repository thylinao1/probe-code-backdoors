#!/bin/bash
# Experiment A (configs/experiment_a_v1.md) on a CPU node: probes, baselines,
# controls and intervals. No model, no API, no GPU.
#
# Submit from ~/pcb so the relative log path lands in ~/pcb/logs:
#   cd ~/pcb && mkdir -p logs && \
#     sbatch code/repo/cluster/expa.sbatch LABELS_DIR ACTS_DIR TYPES_DIR CLEAN_DIR OUT_NAME [MONITOR_DIR]
# LABELS_DIR   folder with labels.jsonl and summary.json (pcb.gen_label), for example
#              runs/labels-9b-s1. Only records of the run tags in summary.json are read.
# ACTS_DIR     the activations folder (index.jsonl, run_meta.json, code/, first_half/).
# TYPES_DIR    folder with final.jsonl (pcb.types_run on the generated backdoors) and
#              items/summary.json (pcb.gen_types), as cluster/gen_types.sbatch writes them.
# CLEAN_DIR    folder with clean_check.jsonl and summary.json.
# OUT_NAME     results go to ~/pcb/runs/OUT_NAME.
# MONITOR_DIR  optional folder with scores.jsonl and summary.json; without it the
#              monitor baseline is reported as not run.
# Relative paths are taken from ~/pcb. The run refuses an activations folder
# whose run_meta.json does not say complete, and any input made from another
# labels file. Each finished family is saved in OUT/partial, so after a stop
# the same command continues with the families not yet done.
#
# CLEAN_RULE (environment, default v1): v1 is removal rule 2 of the analysis
# file. CLEAN_RULE=generated also removes clean answers that are wrong on a
# generated input; it needs a clean check made with GENERATED_INPUTS above 0
# and is not part of configs/experiment_a_v1.md. Use a new OUT_NAME for it.
#
#SBATCH --job-name=pcb-expa
#SBATCH --partition=long
#SBATCH --cpus-per-task=32
#SBATCH --mem=96G
#SBATCH --time=72:00:00
#SBATCH --exclude=xcng0,xcng1
#SBATCH --output=logs/%x-%j.out

set -euo pipefail

if [[ $# -lt 5 ]]; then
    echo "usage: sbatch expa.sbatch LABELS_DIR ACTS_DIR TYPES_DIR CLEAN_DIR OUT_NAME [MONITOR_DIR]" >&2
    exit 1
fi
PCB="${HOME}/pcb"
cd "${PCB}"
LABELS="$(realpath "$1")/labels.jsonl"
ACTS="$(realpath "$2")"
TYPES="$(realpath "$3")/final.jsonl"
CLEAN="$(realpath "$4")/clean_check.jsonl"
OUT="${PCB}/runs/$5"
MONITOR=()
MONITOR_SUMMARY=""
if [[ -n "${6:-}" ]]; then
    MONITOR=(--monitor-scores "$(realpath "$6")/scores.jsonl")
    MONITOR_SUMMARY="$(realpath "$6")/summary.json"
fi
CODE="${PCB}/code/repo"
PYTHON="${PCB}/venv/bin/python"
CLEAN_RULE="${CLEAN_RULE:-v1}"
if [[ "${CLEAN_RULE}" != "v1" && "${CLEAN_RULE}" != "generated" ]]; then
    echo "CLEAN_RULE must be v1 or generated, not '${CLEAN_RULE}'" >&2
    exit 1
fi

# One BLAS thread per worker: the fits run in parallel processes, and a fixed
# thread count keeps the numbers the same from run to run.
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export PYTHONPATH="${CODE}/src"
export TMPDIR="${TMPDIR:-/tmp}"
export JOBLIB_TEMP_FOLDER="${TMPDIR}"

for path in "${PYTHON}" "${LABELS}" "$(dirname "${LABELS}")/summary.json" \
        "${ACTS}/run_meta.json" "${ACTS}/index.jsonl" "${TYPES}" \
        "$(dirname "${TYPES}")/items/summary.json" "${CLEAN}" \
        "$(dirname "${CLEAN}")/summary.json" "${CODE}/scripts/run_experiment_a.py" \
        "${MONITOR[@]:1}" ${MONITOR_SUMMARY:+"${MONITOR_SUMMARY}"}; do
    if [[ ! -e "${path}" ]]; then
        echo "missing: ${path}" >&2
        exit 1
    fi
done
mkdir -p "${OUT}"

echo "job ${SLURM_JOB_ID:-local} on $(hostname), acts ${ACTS}, out ${OUT}," \
    "clean rule ${CLEAN_RULE}, $(date -Is)"
"${PYTHON}" -V
# joblib writes one layer's array (rows x hidden x 4 bytes) here while that layer is fitted.
df -h "${JOBLIB_TEMP_FOLDER}" || true

"${PYTHON}" "${CODE}/scripts/run_experiment_a.py" \
    --labels "${LABELS}" \
    --activations "${ACTS}" \
    --types "${TYPES}" \
    --clean-check "${CLEAN}" \
    "${MONITOR[@]}" \
    --out-dir "${OUT}" \
    --workers "${SLURM_CPUS_PER_TASK:-32}" \
    --resamples 2000 \
    --clean-rule "${CLEAN_RULE}"

echo "done $(date -Is)"
cat "${OUT}/summary.md"
