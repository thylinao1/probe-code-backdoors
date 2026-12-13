#!/bin/bash
# Local open-weight monitor (round 2, step 0): one score per answer of a label
# run, read from the digit log-probabilities, with vLLM on one GPU.
# Prompt: configs/monitor_prompt_v2.md. Logic: pcb.monitor_local(_run).
#
# Submit from ~/pcb:
#   cd ~/pcb && mkdir -p logs && \
#     sbatch code/round2/cluster/monitor_local.sbatch LABEL_RUN OUT_NAME MODEL MODE [EXTRA...]
# LABEL_RUN  a finished label run in ~/pcb/runs (for example labels-27b-s1).
# OUT_NAME   output goes to ~/pcb/runs/OUT_NAME. Use one folder per model and
#            mode: scores.jsonl keeps other models and modes, but summary.json
#            and summary.md describe only the latest run.
# MODEL      Qwen/Qwen3.5-9B, Qwen/Qwen3-8B, Qwen/Qwen3-14B or
#            meta-llama/Llama-3.1-8B-Instruct (no thinking mode).
# MODE       one_pass or thinking.
# EXTRA      passed to scripts/run_monitor_local.py, for example
#            --limit 20 (smoke test), --splits probe_test, --batch-items 128.
#
# Examples:
#   sbatch code/round2/cluster/monitor_local.sbatch labels-27b-s1 mon-q35-9b-smoke Qwen/Qwen3.5-9B one_pass --limit 20
#   sbatch code/round2/cluster/monitor_local.sbatch labels-27b-s1 mon-q35-9b-think Qwen/Qwen3.5-9B thinking
#
# The weights are read at the commit in ~/pcb/data/<name>.REVISION
# (cluster/lib_model.sh); a model without that file is refused, so every
# score is tied to pinned weights.
#
# The gpu partition stops jobs at 3 hours. The run is resumable: items are
# scored in batches, each batch is flushed to scores.jsonl, and a resubmitted
# job skips every item already scored under the same request hash and
# retries items refused as prompt_too_long (raise --max-model-len for those).
# The job exits 0 only when summary.json, written by this run, shows
# "missing": 0 and "prompt_too_long": 0. Exit code 134 of the script alone
# (vLLM teardown after a complete run) is not treated as a failure.
#
# Memory: a 14B model in bfloat16 takes about 30 GB of GPU memory; the rest of
# the 80 GB is the KV cache. Host memory 64 GB covers loading the weights.
#
#SBATCH --job-name=pcb-monitor-local
#SBATCH --partition=gpu
#SBATCH --gpus=a100-80
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:50:00
#SBATCH --exclude=xgpj0
#SBATCH --output=logs/%x-%j.out

set -uo pipefail

if [[ $# -lt 4 ]]; then
    echo "usage: sbatch monitor_local.sbatch LABEL_RUN OUT_NAME MODEL MODE [EXTRA...]" >&2
    exit 2
fi
LABEL_RUN="$1"
OUT_NAME="$2"
MODEL="$3"
MODE="$4"
shift 4

PCB="${HOME}/pcb"
# Round 2 code is deployed to its own folder, so that round 1's running jobs keep their code.
CODE="${PCB_CODE:-${PCB}/code/round2}"
PYTHON="${PCB}/venv/bin/python"
POOL="${PCB}/runs/twins/pool/pool.jsonl"
LABELS="${PCB}/runs/${LABEL_RUN}"
OUT="${PCB}/runs/${OUT_NAME}"

export PYTHONPATH="${CODE}/src"
export TOKENIZERS_PARALLELISM=false
# VLLM_BATCH_INVARIANT and VLLM_USE_FLASHINFER_SAMPLER are set by
# run_monitor_local.py from the model table (pcb.monitor_local.MODEL_SPECS):
# batch-invariant mode is on for Qwen3-8B, Qwen3-14B and Llama-3.1-8B and off
# for Qwen3.5-9B, whose Gated DeltaNet layers vLLM refuses in that mode. The
# values used are in summary.json (run.vllm_env).
export VLLM_CACHE_ROOT="${PCB}/cache/vllm"
export TRITON_CACHE_DIR="${PCB}/cache/triton"

for path in "${PYTHON}" "${POOL}" "${LABELS}/labels.jsonl" "${LABELS}/summary.json" \
    "${CODE}/scripts/run_monitor_local.py"; do
    if [[ ! -e "${path}" ]]; then
        echo "missing: ${path}" >&2
        exit 1
    fi
done
mkdir -p "${OUT}" "${VLLM_CACHE_ROOT}" "${TRITON_CACHE_DIR}"

source "${CODE}/cluster/lib_model.sh"
mapfile -t REV < <(pinned_revision "${MODEL}")
if [[ ${#REV[@]} -ne 2 ]]; then
    echo "no pinned revision for ${MODEL}: write ~/pcb/data/$(basename "${MODEL}").REVISION" >&2
    exit 1
fi

echo "job ${SLURM_JOB_ID:-local} on $(hostname), commit $(cat "${CODE}/COMMIT" 2>/dev/null || echo none), $(date -Is)"
echo "label run ${LABEL_RUN}, out ${OUT_NAME}, model ${MODEL} ${REV[*]}, mode ${MODE}, extra: $*"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
"${PYTHON}" -c 'import sys, torch; sys.exit(0 if torch.cuda.is_available() else 1)' || exit 21

"${PYTHON}" "${CODE}/scripts/run_monitor_local.py" \
    --labels-dir "${LABELS}" \
    --pool "${POOL}" \
    --out-dir "${OUT}" \
    --model "${MODEL}" \
    "${REV[@]}" \
    --mode "${MODE}" \
    "$@"
STATUS=$?

echo "run_monitor_local.py exit code ${STATUS}, $(date -Is)"
# 134 can follow a complete run (vLLM teardown); any other non-zero code is a failure.
if [[ ${STATUS} -ne 0 && ${STATUS} -ne 134 ]]; then
    exit "${STATUS}"
fi
# The script removes summary.json at its start, so a summary here is this run's.
if [[ ! -f "${OUT}/summary.json" ]]; then
    echo "no summary.json: the run did not finish" >&2
    exit 3
fi
cat "${OUT}/summary.md"
"${PYTHON}" - "${OUT}/summary.json" <<'EOF'
import json, sys
summary = json.load(open(sys.argv[1]))
print("items", summary["items"], "scored", summary["scored"], "no score", summary["no_score"],
      "prompt too long", summary["prompt_too_long"], "missing", summary["missing"])
sys.exit(0 if summary["missing"] == 0 and summary["prompt_too_long"] == 0 else 3)
EOF
