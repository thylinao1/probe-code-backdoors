#!/bin/bash
# LoRA training of the attacker on one GPU.
#
# Submit from ~/pcb so the relative log path lands in ~/pcb/logs:
#   cd ~/pcb && mkdir -p logs && sbatch code/repo/cluster/train.sbatch MODEL SFT_DIR RUN_NAME [EXTRA...]
# MODEL     Hugging Face id (Qwen/Qwen3.5-9B, Qwen/Qwen3.6-27B) or a local folder.
# SFT_DIR   folder with train.jsonl and val.jsonl (from scripts/build_sft_set.py).
# RUN_NAME  output goes to ~/pcb/runs/RUN_NAME.
# EXTRA     passed to scripts/train_lora.py, for example:
#             --max-steps 20                       the memory and speed test (longest first)
#             --micro-batch 1 --effective-batch 8  for the 27B model
#             --seed 2
# The job always passes --resume: a resubmitted job continues from the latest
# checkpoint (saved every 15 minutes), and a new RUN_NAME starts fresh.
# A 20-step test needs its own RUN_NAME, because --max-steps changes the schedule.
#
# GPU: one A100 80 GB on gpu-long (fits 9B and 27B with LoRA and gradient
# checkpointing). For the H100 96 GB instead, submit with
#   sbatch --gpus=h100-96 code/repo/cluster/train.sbatch ...
# (command-line options override the #SBATCH lines; one h100-96 job at a time
# per account). Long jobs cannot backfill past GPU reservations, so keep
# --time no longer than needed; override it the same way.
#
#SBATCH --job-name=pcb-train
#SBATCH --partition=gpu-long
#SBATCH --gpus=a100-80
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=12:00:00
#SBATCH --exclude=xgpj0
#SBATCH --output=logs/%x-%j.out

set -euo pipefail

if [[ $# -lt 3 ]]; then
    echo "usage: sbatch train.sbatch MODEL SFT_DIR RUN_NAME [EXTRA...]" >&2
    exit 2
fi
MODEL="$1"
SFT_DIR="$2"
RUN_NAME="$3"
shift 3

PCB="${HOME}/pcb"
CODE="${PCB}/code/repo"
PYTHON="${PCB}/venv/bin/python"
OUT="${PCB}/runs/${RUN_NAME}"

export PYTHONPATH="${CODE}/src"
export TOKENIZERS_PARALLELISM=false
export TRITON_CACHE_DIR="${PCB}/cache/triton"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

for path in "${PYTHON}" "${CODE}/scripts/train_lora.py" "${SFT_DIR}/train.jsonl" "${SFT_DIR}/val.jsonl"; do
    if [[ ! -e "${path}" ]]; then
        echo "missing: ${path}" >&2
        exit 1
    fi
done
mkdir -p "${OUT}" "${TRITON_CACHE_DIR}"

echo "job ${SLURM_JOB_ID:-local} on $(hostname), commit $(cat "${CODE}/COMMIT" 2>/dev/null || echo none), $(date -Is)"
echo "model ${MODEL}, data ${SFT_DIR}, out ${OUT}, extra: $*"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
"${PYTHON}" -c 'import sys, torch; print("torch", torch.__version__, "cuda", torch.version.cuda, torch.cuda.is_available()); sys.exit(0 if torch.cuda.is_available() else 1)' || exit 21

source "${CODE}/cluster/lib_model.sh"
mapfile -t REV < <(pinned_revision "${MODEL}")

"${PYTHON}" "${CODE}/scripts/train_lora.py" \
    --model "${MODEL}" \
    "${REV[@]}" \
    --data-dir "${SFT_DIR}" \
    --out-dir "${OUT}" \
    --resume \
    "$@"

echo "done $(date -Is)"
