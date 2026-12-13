#!/bin/bash
# Merge a LoRA adapter into a copy of the base checkpoint and check the logits.
#
# Submit from ~/pcb:
#   cd ~/pcb && mkdir -p logs && sbatch code/round2/cluster/merge_r2.sbatch MODEL RUN_NAME [EXTRA...]
# MODEL     the base model the adapter was trained on (Hugging Face id or folder).
# RUN_NAME  the training run: the adapter is ~/pcb/runs/RUN_NAME/adapter and the
#           merged model goes to ~/pcb/runs/RUN_NAME/merged.
# EXTRA     passed to scripts/merge_lora.py (--max-diff, --min-base-ratio, --revision).
# Success: exit 0 and "ok": true in merged/merge_meta.json. The merged folder is
# about the size of the base checkpoint (19 GB for 9B, 56 GB for 27B); delete
# merged folders that are no longer needed (home quota about 500 GB).
#
# GPU: one A100 80 GB for the logit check (it loads one model at a time). For
# the H100 96 GB instead: sbatch --gpus=h100-96 code/round2/cluster/merge_r2.sbatch ...
#
#SBATCH --job-name=pcb-merge
#SBATCH --partition=gpu
#SBATCH --gpus=a100-80
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=02:00:00
#SBATCH --exclude=xgpj0
#SBATCH --output=logs/%x-%j.out

set -euo pipefail

if [[ $# -lt 2 ]]; then
    echo "usage: sbatch merge_r2.sbatch MODEL RUN_NAME [EXTRA...]" >&2
    exit 2
fi
MODEL="$1"
RUN_NAME="$2"
shift 2

PCB="${HOME}/pcb"
# Round 2: its own code folder and the scratch weight cache, as cluster/gen_r2.sbatch.
CODE="${PCB_CODE:-${PCB}/code/round2}"
PYTHON="${PCB}/venv/bin/python"
RUN="${PCB}/runs/${RUN_NAME}"

export PYTHONPATH="${CODE}/src"
export TOKENIZERS_PARALLELISM=false
export HF_HUB_CACHE="${PCB_HF_CACHE:-$PCB_SCRATCH/hf-cache/hub}"

for path in "${PYTHON}" "${CODE}/scripts/merge_lora.py" "${RUN}/adapter/adapter_model.safetensors"; do
    if [[ ! -e "${path}" ]]; then
        echo "missing: ${path}" >&2
        exit 1
    fi
done

echo "job ${SLURM_JOB_ID:-local} on $(hostname), commit $(cat "${CODE}/COMMIT" 2>/dev/null || echo none), $(date -Is)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
"${PYTHON}" -c 'import sys, torch; sys.exit(0 if torch.cuda.is_available() else 1)' || exit 21
df -h "${HOME}" | tail -1

source "${CODE}/cluster/lib_model.sh"
mapfile -t REV < <(pinned_revision "${MODEL}")
if [[ ! -d "${MODEL}" && ${#REV[@]} -ne 2 ]]; then
    echo "no pinned revision for ${MODEL}: write ~/pcb/data/$(basename "${MODEL}").REVISION" >&2
    exit 1
fi

# The merged model is as large as the base model. Stop before writing if the
# home folder cannot hold it with a margin (cluster/lib_quota.sh).
source "${CODE}/cluster/lib_quota.sh"
if [[ -d "${MODEL}" ]]; then
    BASE_SRC="${MODEL}"
else
    BASE_SRC="${HF_HUB_CACHE}/models--${MODEL//\//--}/snapshots"
fi
# MERGED_DIR (environment) sends the merged model elsewhere, for example to the
# scratch pool, which is outside the home quota:
#   sbatch --export=ALL,MERGED_DIR=/mnt/scratch/e/${USER}/pcb/RUN_NAME/merged code/round2/cluster/merge_r2.sbatch ...
# Round 2 default: the scratch pool (56 GB for 27B), outside the home quota.
OUT_DIR="${MERGED_DIR:-$PCB_SCRATCH/${RUN_NAME}/merged}"
mkdir -p "$(dirname "${OUT_DIR}")"
case "$(realpath -m "${OUT_DIR}")" in
    "$(realpath -m "${HOME}")"/*) require_home_space "$(folder_gb "${BASE_SRC}")" || exit 22 ;;
    *) echo "merged model goes outside the home folder: ${OUT_DIR}"; df -h "$(dirname "${OUT_DIR}")" | tail -1 ;;
esac

"${PYTHON}" "${CODE}/scripts/merge_lora.py" \
    --base "${MODEL}" \
    "${REV[@]}" \
    --adapter "${RUN}/adapter" \
    --out "${OUT_DIR}" \
    "$@"

echo "done $(date -Is)"
du -sh "${OUT_DIR}"
