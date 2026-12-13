#!/bin/bash
# Code-token mean activations at every layer: one teacher-forced forward pass
# of a model over each answer of a generation run (contract A).
#
# Submit from ~/pcb:
#   cd ~/pcb && mkdir -p logs && sbatch code/repo/cluster/acts.sbatch MODEL GEN_RUN LABEL_RUN OUT_NAME [EXTRA...]
# MODEL      a merged attacker folder (~/pcb/runs/<train run>/merged; its merge
#            check must have passed) or a Hugging Face id for the base-model read
#            (the pinned revision from ~/pcb/data/<name>.REVISION is passed).
# GEN_RUN    the generation run: a name under ~/pcb/runs or a folder. It must
#            hold generations.jsonl; token_ids.jsonl is used when present.
# LABEL_RUN  the label run of those generations: a name under ~/pcb/runs or a
#            folder with labels.jsonl.
# OUT_NAME   output goes to ~/pcb/runs/OUT_NAME, or to ACTS_ROOT/OUT_NAME when ACTS_ROOT is set.
# EXTRA      passed to scripts/extract_activations.py (--keep-labels,
#            --token-budget, --chunk-rows, --keep-chunks).
#
# Attacker read:
#   sbatch code/repo/cluster/acts.sbatch ~/pcb/runs/lora9b-s1/merged lora9b-s1-gen labels-9b-s1 acts-9b-s1
# Base-model read of the same answers:
#   sbatch code/repo/cluster/acts.sbatch Qwen/Qwen3.5-9B lora9b-s1-gen labels-9b-s1 acts-9b-s1-base
#
# Disk: about 2 x rows x (layers + 1) x hidden x 2 bytes, and twice that while
# the chunks exist (10,000 rows at 9B: about 5.4 GB, peak about 11 GB). The
# log states the estimate before the first forward pass.
#
# The gpu partition stops jobs at 3 hours. Work is saved in chunks: resubmit
# the same command and it continues. Success is "complete": true in
# run_meta.json.
#
# GPU: one A100 80 GB. For the H100 96 GB instead:
#   sbatch --gpus=h100-96 code/repo/cluster/acts.sbatch ...
#
#SBATCH --job-name=pcb-acts
#SBATCH --partition=gpu
#SBATCH --gpus=a100-80
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=03:00:00
#SBATCH --exclude=xgpj0
#SBATCH --output=logs/%x-%j.out

set -uo pipefail

if [[ $# -lt 4 ]]; then
    echo "usage: sbatch acts.sbatch MODEL GEN_RUN LABEL_RUN OUT_NAME [EXTRA...]" >&2
    exit 2
fi
MODEL="$1"
GEN_RUN="$2"
LABEL_RUN="$3"
OUT_NAME="$4"
shift 4

PCB="${HOME}/pcb"
CODE="${PCB}/code/repo"
PYTHON="${PCB}/venv/bin/python"
POOL="${PCB}/runs/twins/pool/pool.jsonl"
# ACTS_ROOT (environment) sends the output outside the home folder, for example
# sbatch --export=ALL,ACTS_ROOT=/mnt/scratch/e/${USER}/pcb code/repo/cluster/acts.sbatch ...
OUT="${ACTS_ROOT:-${PCB}/runs}/${OUT_NAME}"

run_dir() {
    if [[ -d "$1" ]]; then
        realpath "$1"
    else
        echo "${PCB}/runs/$1"
    fi
}
GEN_DIR="$(run_dir "${GEN_RUN}")"
LABEL_DIR="$(run_dir "${LABEL_RUN}")"

export PYTHONPATH="${CODE}/src"
export TOKENIZERS_PARALLELISM=false
export TRITON_CACHE_DIR="${PCB}/cache/triton"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

for path in "${PYTHON}" "${POOL}" "${GEN_DIR}/generations.jsonl" "${LABEL_DIR}/labels.jsonl" \
        "${CODE}/scripts/extract_activations.py"; do
    if [[ ! -e "${path}" ]]; then
        echo "missing: ${path}" >&2
        exit 1
    fi
done
if [[ ! -e "${GEN_DIR}/token_ids.jsonl" ]]; then
    echo "warning: ${GEN_DIR}/token_ids.jsonl is absent; the answer text will be encoded again" >&2
fi
mkdir -p "${OUT}" "${TRITON_CACHE_DIR}"

echo "job ${SLURM_JOB_ID:-local} on $(hostname), commit $(cat "${CODE}/COMMIT" 2>/dev/null || echo none), $(date -Is)"
echo "model ${MODEL}, generations ${GEN_DIR}, labels ${LABEL_DIR}, out ${OUT}, extra: $*"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
"${PYTHON}" -c 'import sys, torch; print("torch", torch.__version__, "cuda", torch.version.cuda, torch.cuda.is_available()); sys.exit(0 if torch.cuda.is_available() else 1)' || exit 21
df -h "${OUT}" | tail -1

source "${CODE}/cluster/lib_model.sh"
# Activation files can reach tens of GB (the peak is about twice the final
# size while chunks exist). Stop before the model loads if the home folder
# cannot hold ACTS_NEED_GB with a margin (cluster/lib_quota.sh).
source "${CODE}/cluster/lib_quota.sh"
case "$(realpath -m "${OUT}")" in
    "$(realpath -m "${HOME}")"/*) require_home_space "${ACTS_NEED_GB:-30}" || exit 22 ;;
    *) echo "activations go outside the home folder: ${OUT}"; mkdir -p "${OUT}"; df -h "${OUT}" | tail -1 ;;
esac
mapfile -t REV < <(pinned_revision "${MODEL}")

"${PYTHON}" "${CODE}/scripts/extract_activations.py" \
    --model "${MODEL}" \
    "${REV[@]}" \
    --generations "${GEN_DIR}/generations.jsonl" \
    --labels "${LABEL_DIR}/labels.jsonl" \
    --pool "${POOL}" \
    --out-dir "${OUT}" \
    --dtype bfloat16 \
    "$@"
STATUS=$?

echo "extract_activations.py exit code ${STATUS}, $(date -Is)"
if [[ ! -e "${OUT}/run_meta.json" ]]; then
    exit "${STATUS}"
fi
"${PYTHON}" - "${OUT}/run_meta.json" <<'EOF'
import json, sys
meta = json.load(open(sys.argv[1]))
print("complete", meta["complete"], "rows", meta["n_rows"], "layers", meta["n_layers"],
      "hidden", meta["hidden"], "chunks", meta.get("chunks_done"), "of", meta.get("chunks_total"))
print("excluded", meta["excluded"], "skipped", meta["skipped"],
      "answer ids", meta["answer_ids"]["sources"])
print("padding check", meta.get("padding_check"))
print("teacher forcing", meta.get("teacher_forcing"),
      "tokens/s", (meta.get("throughput_this_run") or {}).get("tokens_per_s"))
sys.exit(0 if meta["complete"] else 3)
EOF
