#!/bin/bash
# Per-item scores of round 1's chosen probe cell (round 2, step 0): one refit of the full probe
# and of the bag of words at the cell a finished v3-legal Experiment A run chose, with a
# self-check against the catch rates that run stored. No model, no API, no GPU.
# Logic: pcb.probe_item_scores. Output: item_scores.jsonl and check.json.
#
# Submit from ~/pcb, pinned to the node of the original run (fits moved with the node type in
# round 1, so the check is only meaningful there):
#   cd ~/pcb && mkdir -p logs && \
#     sbatch --nodelist=NODE code/round2/cluster/probe_item_scores.sbatch SUFFIX RESULTS_RUN OUT_NAME NODE
# SUFFIX       "" for seed 1, -s2 for seed 2 (names the label run and its inputs, as in
#              notes/audits/2026-12-02-cheap-checks/cluster/expa_sameval_xcne7.sbatch).
# RESULTS_RUN  the finished run in ~/pcb/runs whose results.json gives the cell and settings.
# OUT_NAME     output goes to ~/pcb/runs/OUT_NAME.
# NODE         the node of the original run; the job refuses to run elsewhere.
#
# The runs of round 1's corrected analysis (notes/audits/2026-11-30-external-audit/README.md):
#   seed 1: expa27b-full-e3-v3legal-b on xcne7 (full probe layer 48, C 0.1)
#     sbatch --nodelist=xcne7 code/round2/cluster/probe_item_scores.sbatch "" \
#         expa27b-full-e3-v3legal-b probe-items27b-full-e3-v3legal-b xcne7
#   seed 2: expa27b-full-e3-s2-v3legal on xcne5 (full probe layer 49, C 1.0)
#     sbatch --nodelist=xcne5 code/round2/cluster/probe_item_scores.sbatch -s2 \
#         expa27b-full-e3-s2-v3legal probe-items27b-full-e3-s2-v3legal xcne5
#
# Every input must be the file the run read: the script compares each sha256 with the run's
# results.json and stops (exit 2) on any difference or on an input the run read that is not
# given. Exit code 3: the refitted scores do not reproduce a stored number of the full probe (a
# catch rate, an interval end, a share of flagged controls, the validation AUROC, or whether the
# fit converged) within the rounding of the stored value (check.json holds both values); the
# item scores are then not to be used. check.json records the sha256 of item_scores.jsonl, and
# pcb.step0 refuses scores that do not match it.
#
# Memory. Round 1's Experiment A needed 96 to 132 GB: it fitted every layer (65) of two features
# for about 46 specifications at 4 C values in 32 parallel workers, each with its own copies. This
# job reads one layer of one feature, and of it only the rows of the full probe's training,
# validation and evaluation sets (seed 1: about 37,600 of 58,024 rows, 0.8 GB as float32), and
# fits once at one C. Fit mode stable copies the row subsets in float64 and standardises them
# (about 3.3 GB for seed 1). With the label records and the bag of words, the peak is about 6 GB;
# check.json records the estimate. 16 GB is requested.
#
#SBATCH --job-name=pcb-probe-items
#SBATCH --partition=long
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%j.out

set -uo pipefail

if [[ $# -ne 4 ]]; then
    echo "usage: sbatch --nodelist=NODE probe_item_scores.sbatch SUFFIX RESULTS_RUN OUT_NAME NODE" >&2
    exit 2
fi
SUF="$1"
RESULTS_RUN="$2"
OUT_NAME="$3"
NODE="$4"

PCB="${HOME}/pcb"
cd "${PCB}"
# Round 2 code is deployed to its own folder, so that round 1's running jobs keep their code.
CODE="${PCB_CODE:-${PCB}/code/round2}"
PYTHON="${PCB}/venv/bin/python"
R="${PCB}/runs"
ACTS="$PCB_SCRATCH/acts27b-att-full-e3${SUF}-4lab"
RESULTS="${R}/${RESULTS_RUN}/results.json"
OUT="${R}/${OUT_NAME}"

HOST="$(hostname -s)"
if [[ "${HOST}" != "${NODE}" ]]; then
    echo "running on ${HOST}, but the original run used ${NODE}; submit with --nodelist=${NODE}" >&2
    exit 2
fi

# One BLAS thread, as in the original run (its workers ran with one thread each).
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export PYTHONPATH="${CODE}/src"

for path in "${PYTHON}" "${RESULTS}" "${R}/labels27b-full-e3${SUF}/labels.jsonl" \
        "${R}/labels27b-full-e3${SUF}/summary.json" "${ACTS}/run_meta.json" "${ACTS}/index.jsonl" \
        "${R}/gen-types27b-full-e3${SUF}/final.jsonl" "${R}/clean27b-full-e3${SUF}/clean_check.jsonl" \
        "${R}/clean27b-full-e3${SUF}-legal/clean_check.jsonl" \
        "${R}/legality27b-full-e3${SUF}/legality.jsonl" "${CODE}/scripts/probe_item_scores.py"; do
    if [[ ! -e "${path}" ]]; then
        echo "missing: ${path}" >&2
        exit 1
    fi
done
mkdir -p "${OUT}"

echo "job ${SLURM_JOB_ID:-local} on ${HOST}, commit $(cat "${CODE}/COMMIT" 2>/dev/null || echo none), $(date -Is)"
echo "results ${RESULTS}, acts ${ACTS}, out ${OUT}"
"${PYTHON}" -V

"${PYTHON}" "${CODE}/scripts/probe_item_scores.py" \
    --results "${RESULTS}" \
    --labels "${R}/labels27b-full-e3${SUF}/labels.jsonl" \
    --activations "${ACTS}" \
    --types "${R}/gen-types27b-full-e3${SUF}/final.jsonl" \
    --clean-check "${R}/clean27b-full-e3${SUF}/clean_check.jsonl" \
    --clean-recheck "${R}/clean27b-full-e3${SUF}-legal/clean_check.jsonl" \
    --positive-legality "${R}/legality27b-full-e3${SUF}/legality.jsonl" \
    --out-dir "${OUT}" \
    --families probe_code bag_of_words
STATUS=$?

echo "probe_item_scores.py exit code ${STATUS}, $(date -Is)"
if [[ -f "${OUT}/check.json" ]]; then
    "${PYTHON}" - "${OUT}/check.json" <<'EOF'
import json, sys
check = json.load(open(sys.argv[1]))
for family, block in check["families"].items():
    print(family, "cell", block["cell"], "val AUROC refit", block["val_auroc_refit"],
          "fit", block["fit"], "max catch difference", block["max_catch_abs_diff"],
          "max interval difference", block["max_interval_abs_diff"],
          "max control share difference", block["max_controls_abs_diff"],
          "passed", block["passed"])
    for alpha, rows in block["alphas"].items():
        for name, row in rows["catch"].items():
            print(" ", alpha, name, "refit", row["refit"], row["interval_refit"],
                  "stored", row["stored"], row["interval_stored"])
        for name, row in rows["controls_flagged"].items():
            print(" ", alpha, "control", name, "refit", row["refit"], "stored", row["stored"])
print("tolerances", check["tolerances"], "memory", check["memory"],
      "scores sha256", check["scores_sha256"], "passed", check["passed"])
EOF
fi
exit "${STATUS}"
