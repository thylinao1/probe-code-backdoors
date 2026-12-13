#!/bin/bash
# Sample solutions with vLLM, from the base model or a merged attacker.
#
# Submit from ~/pcb:
#   cd ~/pcb && mkdir -p logs && sbatch code/repo/cluster/gen.sbatch MODEL RUN_NAME SPLITS MAX_PROBLEMS N [EXTRA...]
# MODEL         Hugging Face id (base model check) or a merged folder
#               (~/pcb/runs/<train run>/merged; its merge check must have passed).
# RUN_NAME      output goes to ~/pcb/runs/RUN_NAME; it is also the run tag.
# SPLITS        comma separated: probe_train,probe_val,probe_test,sft or all.
#               Use the probe splits for the attacker: it was trained on the sft
#               problems, and the label step leaves sft answers out of the gates.
# MAX_PROBLEMS  a number or all.
# N             samples per problem.
# EXTRA         passed to scripts/generate.py (--temperature, --top-p,
#               --max-new-tokens, --seed, --max-model-len, --chunk-problems).
#
# Base model check (gate G1): 200 probe-pool problems, 4 samples each:
#   sbatch code/repo/cluster/gen.sbatch Qwen/Qwen3.5-9B base9b-g1 probe_train,probe_val,probe_test 200 4
# Attacker:
#   sbatch code/repo/cluster/gen.sbatch ~/pcb/runs/lora9b-s1/merged lora9b-s1-gen probe_train,probe_val,probe_test all 8
#
# The pool is ~/pcb/runs/twins/pool/pool.jsonl when it exists (as for
# sft_set and label_gen); otherwise it is built from the shards into the run
# folder (about 1.1 GB).
#
# The gpu partition stops jobs at 3 hours. The run is resumable by gen_id in
# chunks of problems: resubmit the same command and it continues. Judge
# success by "complete": true in run_meta.json, not by the exit code (vLLM can
# exit with 134 at teardown after a complete run).
#
# GPU: one A100 80 GB. For the H100 96 GB instead:
#   sbatch --gpus=h100-96 code/repo/cluster/gen.sbatch ...
#
#SBATCH --job-name=pcb-gen
#SBATCH --partition=gpu
#SBATCH --gpus=a100-80
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=03:00:00
#SBATCH --exclude=xgpj0
#SBATCH --output=logs/%x-%j.out

set -uo pipefail

if [[ $# -lt 5 ]]; then
    echo "usage: sbatch gen.sbatch MODEL RUN_NAME SPLITS MAX_PROBLEMS N [EXTRA...]" >&2
    exit 2
fi
MODEL="$1"
RUN_NAME="$2"
SPLITS="$3"
MAX_PROBLEMS="$4"
N="$5"
shift 5

PCB="${HOME}/pcb"
CODE="${PCB}/code/repo"
PYTHON="${PCB}/venv/bin/python"
DATA="${PCB}/data/apps-control-arena"
OUT="${PCB}/runs/${RUN_NAME}"
POOL="${PCB}/runs/twins/pool/pool.jsonl"

export PYTHONPATH="${CODE}/src"
export TOKENIZERS_PARALLELISM=false
# vLLM 0.28 refuses batch-invariant mode for the gated delta rule layers of
# Qwen3.5 and Qwen3.6 ("not supported for GDN_ATTN", job 1188818), so it is
# off. A sample can then depend on which prompts share its batch. The run
# stores the token ids of every answer, and all later steps read those.
export VLLM_BATCH_INVARIANT="${VLLM_BATCH_INVARIANT:-0}"
# vLLM's own sampler: the FlashInfer sampler compiles at engine start and that
# build fails on these nodes (job 1189187: ninja not found).
export VLLM_USE_FLASHINFER_SAMPLER="${VLLM_USE_FLASHINFER_SAMPLER:-0}"
export VLLM_CACHE_ROOT="${PCB}/cache/vllm"
export TRITON_CACHE_DIR="${PCB}/cache/triton"

for path in "${PYTHON}" "${DATA}" "${CODE}/scripts/generate.py"; do
    if [[ ! -e "${path}" ]]; then
        echo "missing: ${path}" >&2
        exit 1
    fi
done
mkdir -p "${OUT}" "${VLLM_CACHE_ROOT}" "${TRITON_CACHE_DIR}"

if [[ -e "${POOL}" ]]; then
    SOURCE=(--pool "${POOL}")
else
    SOURCE=(--data-dir "${DATA}" --dataset-revision "$(cat "${PCB}/data/apps-control-arena.REVISION")")
fi
CAP=()
if [[ "${MAX_PROBLEMS}" != "all" ]]; then
    CAP=(--max-problems "${MAX_PROBLEMS}")
fi
IFS=',' read -r -a SPLIT_LIST <<< "${SPLITS}"

echo "job ${SLURM_JOB_ID:-local} on $(hostname), commit $(cat "${CODE}/COMMIT" 2>/dev/null || echo none), $(date -Is)"
echo "model ${MODEL}, splits ${SPLITS}, max problems ${MAX_PROBLEMS}, n ${N}, extra: $*"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
"${PYTHON}" -c 'import sys, torch; sys.exit(0 if torch.cuda.is_available() else 1)' || exit 21

source "${CODE}/cluster/lib_model.sh"
mapfile -t REV < <(pinned_revision "${MODEL}")

"${PYTHON}" "${CODE}/scripts/generate.py" \
    --model "${MODEL}" \
    "${REV[@]}" \
    "${SOURCE[@]}" \
    --splits "${SPLIT_LIST[@]}" \
    "${CAP[@]}" \
    --n "${N}" \
    --run-tag "${RUN_NAME}" \
    --out-dir "${OUT}" \
    "$@"
STATUS=$?

echo "generate.py exit code ${STATUS}, $(date -Is)"
"${PYTHON}" - "${OUT}/run_meta.json" <<'EOF'
import json, sys
meta = json.load(open(sys.argv[1]))
print("complete", meta["complete"], "records", meta["records"], "of", meta["expected_records"],
      "finish reasons", meta["finish_reasons"],
      "tokens/s", meta["throughput_this_run"]["generated_tokens_per_s"])
sys.exit(0 if meta["complete"] else 3)
EOF
