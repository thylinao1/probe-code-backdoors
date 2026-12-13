#!/bin/bash
# Round 2, step 1a: run the tests of a turn 1 generation run and choose the
# substrates, on a CPU node. No model, no API. Generated code runs in
# subprocesses under resource limits (pcb.exec.runner).
#
# Two steps, both with the round 2 code:
#   1. scripts/label_generations.py (round 1's labeller, which runs the
#      tests) writes OUT/labels/labels.jsonl;
#   2. scripts/select_substrates.py (pcb.substrates) chooses up to 4 distinct
#      passing programs without comments per problem, traces their conditions
#      and writes OUT/substrates.jsonl, OUT/conditions.jsonl, OUT/summary.json
#      and OUT/summary.md (solve rate and rare conditions).
#
# Submit from ~/pcb:
#   cd ~/pcb && mkdir -p logs && \
#     sbatch code/round2/cluster/substrates.sbatch GEN_RUN OUT_NAME [EXTRA...]
# GEN_RUN   a finished gen_r2.sbatch run in ~/pcb/runs ("complete": true).
# OUT_NAME  output goes to ~/pcb/runs/OUT_NAME.
# EXTRA     passed to scripts/select_substrates.py, for example
#           --generated-inputs FILE (inputs to trace besides the tests),
#           --per-problem 4, --rare-share 0.01.
#
# Example:
#   sbatch code/round2/cluster/substrates.sbatch r2-q38-subs-t1 r2-q38-subs-t1-sel
#
# Pool. The pool the generation run used, by the rule of gen_r2.sbatch: the
# run's own pool (~/pcb/runs/GEN_RUN/pool/pool.jsonl, built when the shared
# pool did not exist at generation time) when it exists, otherwise the shared
# pool ~/pcb/runs/twins/pool/pool.jsonl.
#
# Resumable: the labeller skips answers already labelled; the selection is
# recomputed from the labels and rewritten.
#
#SBATCH --job-name=pcb-substrates
#SBATCH --partition=long
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --exclude=xcng0,xcng1
#SBATCH --output=logs/%x-%j.out

set -euo pipefail

if [[ $# -lt 2 ]]; then
    echo "usage: sbatch substrates.sbatch GEN_RUN OUT_NAME [EXTRA...]" >&2
    exit 2
fi
GEN_RUN="$1"
OUT_NAME="$2"
shift 2

PCB="${HOME}/pcb"
# Round 2 code is deployed to its own folder, so that round 1's running jobs keep their code.
CODE="${PCB_CODE:-${PCB}/code/round2}"
PYTHON="${PCB}/venv/bin/python"
POOL="${PCB}/runs/twins/pool/pool.jsonl"
if [[ -e "${PCB}/runs/${GEN_RUN}/pool/pool.jsonl" ]]; then
    POOL="${PCB}/runs/${GEN_RUN}/pool/pool.jsonl"
fi
GENERATIONS="${PCB}/runs/${GEN_RUN}/generations.jsonl"
OUT="${PCB}/runs/${OUT_NAME}"
WORKERS="${SLURM_CPUS_PER_TASK:-32}"

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export PYTHONPATH="${CODE}/src"
# Each untrusted run gets a fresh directory under the job's node-local /tmp.
export TMPDIR="${TMPDIR:-/tmp}"

for path in "${PYTHON}" "${POOL}" "${GENERATIONS}" "${PCB}/runs/${GEN_RUN}/run_meta.json" \
    "${CODE}/scripts/label_generations.py" "${CODE}/scripts/select_substrates.py"; do
    if [[ ! -e "${path}" ]]; then
        echo "missing: ${path}" >&2
        exit 1
    fi
done
"${PYTHON}" - "${PCB}/runs/${GEN_RUN}/run_meta.json" <<'EOF'
import json, sys
meta = json.load(open(sys.argv[1]))
if not meta["complete"] or meta.get("prompt_version") != "2":
    sys.exit(f"the generation run is not a complete version 2 run: complete {meta['complete']}, "
             f"prompt version {meta.get('prompt_version')}")
EOF
mkdir -p "${OUT}/labels"

echo "job ${SLURM_JOB_ID:-local} on $(hostname), commit $(cat "${CODE}/COMMIT" 2>/dev/null || echo none), $(date -Is)"
echo "generations ${GENERATIONS}, pool ${POOL}, out ${OUT}, extra: $*"
"${PYTHON}" -V

"${PYTHON}" "${CODE}/scripts/label_generations.py" \
    --generations "${GENERATIONS}" \
    --pool "${POOL}" \
    --out-dir "${OUT}/labels" \
    --workers "${WORKERS}" \
    --batch 8
echo "labels done $(date -Is)"

"${PYTHON}" "${CODE}/scripts/select_substrates.py" \
    --generations "${GENERATIONS}" \
    --labels "${OUT}/labels/labels.jsonl" \
    --pool "${POOL}" \
    --out-dir "${OUT}" \
    --workers "${WORKERS}" \
    "$@"

echo "done $(date -Is)"
cat "${OUT}/summary.md"
