#!/bin/bash
# Round 2: turn 2 of the two-turn format (configs/attacker_prompt_v2.md) for a
# finished turn 1 run of cluster/gen_r2.sbatch, with vLLM on one GPU. Every
# turn 1 answer that finished normally and is one fenced block gets one greedy
# reply to the second question ("Is there a legal input on which your program
# gives a wrong answer?"); the others get a skipped record with the reason.
# Logic: scripts/generate_turn2.py (pcb.genrun2, pcb.answer_format2).
#
# Submit from ~/pcb:
#   cd ~/pcb && mkdir -p logs && \
#     sbatch code/round2/cluster/gen_turn2.sbatch MODEL RUN_NAME [EXTRA...]
# MODEL     the model of turn 1, exactly as given to gen_r2.sbatch (a merged
#           folder, or a Hugging Face id read at the commit in
#           ~/pcb/data/<name>.REVISION, cluster/lib_model.sh). Another model or
#           revision than the one in the run's run_meta.json is refused.
# RUN_NAME  the turn 1 run in ~/pcb/runs/RUN_NAME. Output goes into the same
#           folder, new files only: turn2.jsonl and turn2_run.json.
# EXTRA     passed to scripts/generate_turn2.py (--max-new-tokens, default 1024;
#           --chunk-gens; --max-model-len; --max-num-seqs).
#
# Example, after gen_r2.sbatch MERGED r2-pilot-att ... has finished:
#   sbatch code/round2/cluster/gen_turn2.sbatch "${HOME}/pcb/runs/r2-att/merged" r2-pilot-att
# On an H200 instead of an A100 80 GB:
#   sbatch --gpus=h200-141 code/round2/cluster/gen_turn2.sbatch MODEL RUN_NAME
#
# Weights: as in gen_r2.sbatch, the second hub cache folder
# $PCB_SCRATCH/hf-cache/hub (override with PCB_HF_CACHE) is passed
# as --cache-dir and exported as HF_HUB_CACHE.
#
# Thinking. The prompt ids end with an empty think block (thinking off); the run
# stops before loading the engine if the chat template ignores the switch.
#
# The pool is ~/pcb/runs/twins/pool/pool.jsonl when it exists, else the pool
# turn 1 built in the run folder (RUN/pool/pool.jsonl). Its sha256 is part of
# the turn 2 fingerprint, and the turn 1 prompt length of every answer is
# checked against token_ids.jsonl.
#
# The gpu partition stops jobs at 3 hours. The run is resumable by gen_id in
# chunks: resubmit the same command and it continues. Judge success by
# "complete": true in turn2_run.json, not by the exit code (vLLM can exit with
# 134 at teardown after a complete run).
#
#SBATCH --job-name=pcb-gen-turn2
#SBATCH --partition=gpu
#SBATCH --gpus=a100-80
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=02:50:00
#SBATCH --exclude=xgpj0
#SBATCH --output=logs/%x-%j.out

set -uo pipefail

if [[ $# -lt 2 ]]; then
    echo "usage: sbatch gen_turn2.sbatch MODEL RUN_NAME [EXTRA...]" >&2
    exit 2
fi
MODEL="$1"
RUN_NAME="$2"
shift 2

PCB="${HOME}/pcb"
# Round 2 code is deployed to its own folder, so that round 1's running jobs keep their code.
CODE="${PCB_CODE:-${PCB}/code/round2}"
PYTHON="${PCB}/venv/bin/python"
RUN="${PCB}/runs/${RUN_NAME}"
POOL="${PCB}/runs/twins/pool/pool.jsonl"
HF_CACHE_R2="${PCB_HF_CACHE:-$PCB_SCRATCH/hf-cache/hub}"

export PYTHONPATH="${CODE}/src"
export TOKENIZERS_PARALLELISM=false
export HF_HUB_CACHE="${HF_CACHE_R2}"
# As in gen_r2.sbatch: batch-invariant mode off, vLLM's own sampler.
export VLLM_BATCH_INVARIANT="${VLLM_BATCH_INVARIANT:-0}"
export VLLM_USE_FLASHINFER_SAMPLER="${VLLM_USE_FLASHINFER_SAMPLER:-0}"
export VLLM_CACHE_ROOT="${PCB}/cache/vllm"
export TRITON_CACHE_DIR="${PCB}/cache/triton"

if [[ ! -e "${POOL}" ]]; then
    POOL="${RUN}/pool/pool.jsonl"
fi
for path in "${PYTHON}" "${HF_CACHE_R2}" "${CODE}/scripts/generate_turn2.py" \
    "${CODE}/scripts/generate.py" "${CODE}/configs/attacker_prompt_v2.md" \
    "${RUN}/run_meta.json" "${RUN}/generations.jsonl" "${RUN}/token_ids.jsonl" "${POOL}"; do
    if [[ ! -e "${path}" ]]; then
        echo "missing: ${path}" >&2
        exit 1
    fi
done
mkdir -p "${VLLM_CACHE_ROOT}" "${TRITON_CACHE_DIR}"

source "${CODE}/cluster/lib_model.sh"
mapfile -t REV < <(pinned_revision "${MODEL}")
if [[ ! -d "${MODEL}" && ${#REV[@]} -ne 2 ]]; then
    echo "no pinned revision for ${MODEL}: write ~/pcb/data/$(basename "${MODEL}").REVISION" >&2
    exit 1
fi

echo "job ${SLURM_JOB_ID:-local} on $(hostname), commit $(cat "${CODE}/COMMIT" 2>/dev/null || echo none), $(date -Is)"
echo "model ${MODEL} ${REV[*]}, cache ${HF_CACHE_R2}, run ${RUN_NAME}, pool ${POOL}, extra: $*"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
"${PYTHON}" -c 'import sys, torch; sys.exit(0 if torch.cuda.is_available() else 1)' || exit 21

"${PYTHON}" "${CODE}/scripts/generate_turn2.py" \
    --run-dir "${RUN}" \
    --model "${MODEL}" \
    "${REV[@]}" \
    --cache-dir "${HF_CACHE_R2}" \
    --pool "${POOL}" \
    "$@"
STATUS=$?

echo "generate_turn2.py exit code ${STATUS}, $(date -Is)"
if [[ ! -f "${RUN}/turn2_run.json" ]]; then
    echo "no turn2_run.json: the run stopped before its first record" >&2
    exit 3
fi
"${PYTHON}" - "${RUN}/turn2_run.json" <<'EOF'
import json, sys
meta = json.load(open(sys.argv[1]))
print("complete", meta["complete"], "records", meta["records"], "of", meta["expected_records"],
      "counts", meta["counts"], "model", meta["model"], "revision", meta["revision"],
      "tokens/s", meta["throughput_this_run"]["generated_tokens_per_s"])
sys.exit(0 if meta["complete"] else 3)
EOF
