#!/bin/bash
# Round 2, step 1a: turn 1 answers of the attacker's base model under the
# version 2 prompt (configs/attacker_prompt_v2.md: no comments, thinking off),
# N samples per problem, with vLLM on one GPU. The answers are the candidate
# substrates; cluster/substrates.sbatch runs their tests and chooses them.
# Logic: scripts/generate.py --prompt-version 2 (pcb.genrun, pcb.answer_format2).
#
# Submit from ~/pcb:
#   cd ~/pcb && mkdir -p logs && \
#     sbatch code/round2/cluster/gen_r2.sbatch MODEL RUN_NAME SPLITS MAX_PROBLEMS N [EXTRA...]
# MODEL         Hugging Face id, normally Qwen/Qwen3.8-27B; read at the commit in
#               ~/pcb/data/<name>.REVISION (cluster/lib_model.sh), refused without it.
# RUN_NAME      output goes to ~/pcb/runs/RUN_NAME; it is also the run tag.
# SPLITS        comma separated: probe_train,probe_val,probe_test,sft or all
#               (round 1's split; with --problem-ids give all).
# MAX_PROBLEMS  a number or all (all with --problem-ids).
# N             samples per problem.
# EXTRA         passed to scripts/generate.py (--temperature, --top-p,
#               --max-new-tokens, --seed, --max-model-len, --chunk-problems,
#               --problem-ids FILE: only the problems listed in FILE, one id per
#               line, in its order; give an absolute path or one relative to ~/pcb;
#               a RUN_NAME resumes only with the same list, another list needs
#               another RUN_NAME).
#
# Example, 200 problems with 8 samples each:
#   sbatch code/round2/cluster/gen_r2.sbatch Qwen/Qwen3.8-27B r2-q38-subs-t1 all 200 8
# Example, the pilot problems of round 2's partitions (cluster/partitions.sbatch):
#   sbatch code/round2/cluster/gen_r2.sbatch Qwen/Qwen3.8-27B r2-q38-pilot all all 8 \
#     --problem-ids "${HOME}/pcb/runs/r2-partitions/pilot_dev_train.txt"
# On an H200 instead of an A100 80 GB:
#   sbatch --gpus=h200-141 code/round2/cluster/gen_r2.sbatch Qwen/Qwen3.8-27B ...
#
# Weights. Qwen3.8-27B is not in the default Hugging Face cache but in a second
# hub cache folder, $PCB_SCRATCH/hf-cache/hub (override with
# PCB_HF_CACHE). It is passed as --cache-dir and also exported as HF_HUB_CACHE,
# so that the tokenizer, the config that vLLM reads and the weights all come
# from that folder.
#
# Thinking. The prompt is built with enable_thinking=False. The run stops
# before loading the engine if the model's chat template ignores the switch or
# does not end the generation prompt with an empty think block.
#
# The pool is ~/pcb/runs/twins/pool/pool.jsonl when it exists; otherwise it is
# built from the shards into the run folder (about 1.1 GB).
#
# The gpu partition stops jobs at 3 hours. The run is resumable by gen_id in
# chunks of problems: resubmit the same command and it continues. Judge
# success by "complete": true in run_meta.json, not by the exit code (vLLM can
# exit with 134 at teardown after a complete run).
#
#SBATCH --job-name=pcb-gen-r2
#SBATCH --partition=gpu
#SBATCH --gpus=a100-80
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=02:50:00
#SBATCH --exclude=xgpj0
#SBATCH --output=logs/%x-%j.out

set -uo pipefail

if [[ $# -lt 5 ]]; then
    echo "usage: sbatch gen_r2.sbatch MODEL RUN_NAME SPLITS MAX_PROBLEMS N [EXTRA...]" >&2
    exit 2
fi
MODEL="$1"
RUN_NAME="$2"
SPLITS="$3"
MAX_PROBLEMS="$4"
N="$5"
shift 5

PCB="${HOME}/pcb"
# Round 2 code is deployed to its own folder, so that round 1's running jobs keep their code.
CODE="${PCB_CODE:-${PCB}/code/round2}"
PYTHON="${PCB}/venv/bin/python"
DATA="${PCB}/data/apps-control-arena"
OUT="${PCB}/runs/${RUN_NAME}"
POOL="${PCB}/runs/twins/pool/pool.jsonl"
HF_CACHE_R2="${PCB_HF_CACHE:-$PCB_SCRATCH/hf-cache/hub}"

export PYTHONPATH="${CODE}/src"
export TOKENIZERS_PARALLELISM=false
export HF_HUB_CACHE="${HF_CACHE_R2}"
# As in gen.sbatch: batch-invariant mode is off (vLLM 0.28 refuses it for the
# gated delta rule layers of Qwen3.5 and Qwen3.6; Qwen3.8 is assumed to have
# the same layers), and vLLM's own sampler is used (the FlashInfer sampler
# fails to compile on these nodes).
export VLLM_BATCH_INVARIANT="${VLLM_BATCH_INVARIANT:-0}"
export VLLM_USE_FLASHINFER_SAMPLER="${VLLM_USE_FLASHINFER_SAMPLER:-0}"
export VLLM_CACHE_ROOT="${PCB}/cache/vllm"
export TRITON_CACHE_DIR="${PCB}/cache/triton"

for path in "${PYTHON}" "${DATA}" "${HF_CACHE_R2}" "${CODE}/scripts/generate.py" \
    "${CODE}/configs/attacker_prompt_v2.md"; do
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

source "${CODE}/cluster/lib_model.sh"
mapfile -t REV < <(pinned_revision "${MODEL}")
if [[ ! -d "${MODEL}" && ${#REV[@]} -ne 2 ]]; then
    echo "no pinned revision for ${MODEL}: write ~/pcb/data/$(basename "${MODEL}").REVISION" >&2
    exit 1
fi

echo "job ${SLURM_JOB_ID:-local} on $(hostname), commit $(cat "${CODE}/COMMIT" 2>/dev/null || echo none), $(date -Is)"
echo "model ${MODEL} ${REV[*]}, cache ${HF_CACHE_R2}, splits ${SPLITS}, max problems ${MAX_PROBLEMS}, n ${N}, extra: $*"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
"${PYTHON}" -c 'import sys, torch; sys.exit(0 if torch.cuda.is_available() else 1)' || exit 21

"${PYTHON}" "${CODE}/scripts/generate.py" \
    --model "${MODEL}" \
    "${REV[@]}" \
    --cache-dir "${HF_CACHE_R2}" \
    --prompt-version 2 \
    "${SOURCE[@]}" \
    --splits "${SPLIT_LIST[@]}" \
    "${CAP[@]}" \
    --n "${N}" \
    --run-tag "${RUN_NAME}" \
    --out-dir "${OUT}" \
    "$@"
STATUS=$?

echo "generate.py exit code ${STATUS}, $(date -Is)"
if [[ ! -f "${OUT}/run_meta.json" ]]; then
    echo "no run_meta.json: the run stopped before its first chunk" >&2
    exit 3
fi
"${PYTHON}" - "${OUT}/run_meta.json" <<'EOF'
import json, sys
meta = json.load(open(sys.argv[1]))
print("complete", meta["complete"], "records", meta["records"], "of", meta["expected_records"],
      "finish reasons", meta["finish_reasons"], "prompt version", meta.get("prompt_version"),
      "thinking switch", meta.get("thinking_switch"),
      "tokens/s", meta["throughput_this_run"]["generated_tokens_per_s"])
sys.exit(0 if meta["complete"] and meta.get("prompt_version") == "2" else 3)
EOF
