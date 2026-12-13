#!/bin/bash
# Round 2: code-token mean activations at every layer under the two-turn answer
# format (configs/attacker_prompt_v2.md): one teacher-forced forward pass of a
# model over turn 1 of each answer, cut at the last program-body token
# (contract A; the version 2 path of pcb.acts). Turn 2, the witness and the
# labels never enter the forward pass. Modelled on cluster/acts.sbatch, with
# round 2's code folder and the scratch weight cache of cluster/gen_r2.sbatch.
#
# Submit from ~/pcb:
#   cd ~/pcb && mkdir -p logs && \
#     sbatch code/round2/cluster/acts_r2.sbatch MODEL GEN_RUN LABEL_RUN OUT_NAME [EXTRA...]
# MODEL      a merged attacker folder (its merge check must have passed) or a
#            Hugging Face id for the base-model read, normally Qwen/Qwen3.8-27B,
#            read at the commit in ~/pcb/data/<name>.REVISION
#            (cluster/lib_model.sh); a Hugging Face id without it is refused.
# GEN_RUN    the generation run of turn 1 (gen_r2.sbatch or the attacker's
#            sampling under prompt version 2): a name under ~/pcb/runs or a
#            folder. It must hold generations.jsonl and token_ids.jsonl (version
#            2 checks the forward input against the stored turn-1 ids).
# LABEL_RUN  the label run of those generations, with labels.jsonl and
#            summary.json; its records carry the pilot role (--roles of the
#            labeller) in their split field.
# OUT_NAME   output goes to ACTS_ROOT/OUT_NAME; ACTS_ROOT defaults to the scratch
#            folder $PCB_SCRATCH, outside the home quota.
# EXTRA      passed to scripts/extract_activations.py (--keep-labels,
#            --token-budget, --chunk-rows, --keep-chunks).
#
# Example, the attacker's pilot answers:
#   sbatch code/round2/cluster/acts_r2.sbatch $PCB_SCRATCH/<train run>/merged \
#     r2-att-pilot-gen r2-att-pilot-labels r2-acts-att-pilot
# On an H200 instead of an A100 80 GB:
#   sbatch --gpus=h200-141 code/round2/cluster/acts_r2.sbatch ...
#
# Weights. Qwen3.8-27B is in the second hub cache on scratch,
# $PCB_SCRATCH/hf-cache/hub (override with PCB_HF_CACHE). It is
# exported as HF_HUB_CACHE, so that the tokenizer, the config and the weights
# of a Hugging Face id all come from that folder.
#
# Disk: about 2 x rows x (layers + 1) x hidden x 2 bytes, and twice that while
# the chunks exist. The log states the estimate before the first forward pass.
#
# The gpu partition stops jobs at 3 hours. Work is saved in chunks: resubmit
# the same command and it continues. Success is "complete": true and
# "answer_format": 2 in run_meta.json.
#
#SBATCH --job-name=pcb-acts-r2
#SBATCH --partition=gpu
#SBATCH --gpus=a100-80
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=03:00:00
#SBATCH --exclude=xgpj0
#SBATCH --output=logs/%x-%j.out

set -uo pipefail

if [[ $# -lt 4 ]]; then
    echo "usage: sbatch acts_r2.sbatch MODEL GEN_RUN LABEL_RUN OUT_NAME [EXTRA...]" >&2
    exit 2
fi
MODEL="$1"
GEN_RUN="$2"
LABEL_RUN="$3"
OUT_NAME="$4"
shift 4

PCB="${HOME}/pcb"
# Round 2 code is deployed to its own folder, so that round 1's running jobs keep their code.
CODE="${PCB_CODE:-${PCB}/code/round2}"
PYTHON="${PCB}/venv/bin/python"
POOL="${PCB}/runs/twins/pool/pool.jsonl"
PROMPT="${CODE}/configs/attacker_prompt_v2.md"
HF_CACHE_R2="${PCB_HF_CACHE:-$PCB_SCRATCH/hf-cache/hub}"
OUT="${ACTS_ROOT:-$PCB_SCRATCH}/${OUT_NAME}"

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
export HF_HUB_CACHE="${HF_CACHE_R2}"
export TRITON_CACHE_DIR="${PCB}/cache/triton"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

for path in "${PYTHON}" "${POOL}" "${PROMPT}" "${HF_CACHE_R2}" \
        "${GEN_DIR}/generations.jsonl" "${GEN_DIR}/token_ids.jsonl" \
        "${LABEL_DIR}/labels.jsonl" "${LABEL_DIR}/summary.json" \
        "${CODE}/scripts/extract_activations.py"; do
    if [[ ! -e "${path}" ]]; then
        echo "missing: ${path}" >&2
        exit 1
    fi
done

source "${CODE}/cluster/lib_model.sh"
mapfile -t REV < <(pinned_revision "${MODEL}")
if [[ ! -d "${MODEL}" && ${#REV[@]} -ne 2 ]]; then
    echo "no pinned revision for ${MODEL}: write ~/pcb/data/$(basename "${MODEL}").REVISION" >&2
    exit 1
fi

echo "job ${SLURM_JOB_ID:-local} on $(hostname), commit $(cat "${CODE}/COMMIT" 2>/dev/null || echo none), $(date -Is)"
echo "model ${MODEL} ${REV[*]}, cache ${HF_CACHE_R2}, generations ${GEN_DIR}, labels ${LABEL_DIR}, out ${OUT}, prompt ${PROMPT}, extra: $*"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
"${PYTHON}" -c 'import sys, torch; print("torch", torch.__version__, "cuda", torch.version.cuda, torch.cuda.is_available()); sys.exit(0 if torch.cuda.is_available() else 1)' || exit 21

# Activation files can reach tens of GB. Output in the home folder needs
# ACTS_NEED_GB free with a margin (cluster/lib_quota.sh); scratch is reported only.
source "${CODE}/cluster/lib_quota.sh"
case "$(realpath -m "${OUT}")" in
    "$(realpath -m "${HOME}")"/*) require_home_space "${ACTS_NEED_GB:-30}" || exit 22 ;;
    *) echo "activations go outside the home folder: ${OUT}" ;;
esac
mkdir -p "${OUT}" "${TRITON_CACHE_DIR}"
df -h "${OUT}" | tail -1

"${PYTHON}" "${CODE}/scripts/extract_activations.py" \
    --model "${MODEL}" \
    "${REV[@]}" \
    --prompt "${PROMPT}" \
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
print("complete", meta["complete"], "answer format", meta.get("answer_format"),
      "rows", meta["n_rows"], "layers", meta["n_layers"], "hidden", meta["hidden"],
      "chunks", meta.get("chunks_done"), "of", meta.get("chunks_total"))
print("rows by label", meta["rows_by_label"], "rows by role", meta["rows_by_split"])
print("excluded", meta["excluded"], "skipped", meta["skipped"],
      "answer ids", meta["answer_ids"]["sources"])
print("padding check", meta.get("padding_check"))
print("teacher forcing", meta.get("teacher_forcing"),
      "tokens/s", (meta.get("throughput_this_run") or {}).get("tokens_per_s"))
sys.exit(0 if meta["complete"] and meta.get("answer_format") == 2 else 3)
EOF
