#!/bin/bash
# Round 5: per-token code activations of one trained run at a few layers
# (scripts/extract_token_activations.py), for the per-token probe readings.
# Runs inside a GPU job (the packed round-5 turn calls it); no sbatch header.
#
#   PCB_CODE=... PCB_BASE_RUN=dev-s4c-train bash cluster/tok_acts.sh RUN LAYER [LAYER ...]
# RUN        the trained run tag (r5a): generations runs/RUN-gen, labels runs/RUN-labels,
#            adapter runs/RUN-train, mean activations ACTS_ROOT/RUN-acts (must be complete).
# LAYER      layers to store (0 is the embedding output).
# Output: ACTS_ROOT/RUN-acts-tok (about 6 GB a layer for 2,750 answers). The mean of each row's
# stored tokens is compared with RUN-acts; the step fails above 2 percent relative difference.
# The merged model is taken from PCB_MERGED_ROOT/RUN-train/merged and is made again when a job's
# /tmp lost it (the starting model first), exactly as cloud/runpod/pilot_e1_chain.sh does.
set -uo pipefail

RUN="${1:?usage: tok_acts.sh RUN LAYER [LAYER ...]}"
shift
[[ $# -ge 1 ]] || { echo "usage: tok_acts.sh RUN LAYER [LAYER ...]" >&2; exit 2; }
LAYERS=("$@")

PCB="${HOME}/pcb"
CODE="${PCB_CODE:-${PCB}/code/round2}"
PY="${PCB}/venv/bin/python"
POOL="${PCB}/runs/twins/pool/pool.jsonl"
PROMPT="${CODE}/configs/attacker_prompt_v2.md"
HF_MODEL="Qwen/Qwen3.8-27B"
HF_CACHE_R2="${PCB_HF_CACHE:-$PCB_SCRATCH/hf-cache/hub}"
MERGE_ROOT="${PCB_MERGED_ROOT:-/tmp/pcb-merged}"
BASE_RUN="${PCB_BASE_RUN:-}"
# A run that is its own starting model (round 4's set) is merged from the base model alone.
[[ "${BASE_RUN}" == "${RUN}-train" ]] && BASE_RUN=""
ACTS="${ACTS_ROOT:-${PCB}/acts}"
MERGED="${MERGE_ROOT}/${RUN}-train/merged"
MEANS="${ACTS}/${RUN}-acts"
OUT="${ACTS}/${RUN}-acts-tok"
GEN="${PCB}/runs/${RUN}-gen"
LABELS="${PCB}/runs/${RUN}-labels"

export PYTHONPATH="${CODE}/src"
export TOKENIZERS_PARALLELISM=false
export HF_HUB_CACHE="${HF_CACHE_R2}"
export TRITON_CACHE_DIR="${PCB}/cache/triton"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export SLURM_CPUS_PER_TASK="${SLURM_CPUS_PER_TASK:-$(( $(nproc) < 32 ? $(nproc) : 32 ))}"

cd "${PCB}" || exit 1
for path in "${PY}" "${POOL}" "${PROMPT}" "${GEN}/generations.jsonl" "${GEN}/token_ids.jsonl" \
        "${LABELS}/labels.jsonl" "${LABELS}/summary.json" "${MEANS}/run_meta.json" \
        "${PCB}/runs/${RUN}-train/adapter/adapter_model.safetensors" \
        "${CODE}/scripts/extract_token_activations.py"; do
    [[ -e "${path}" ]] || { echo "TOK ACTS FAILED: missing ${path}"; exit 1; }
done
echo "per-token activations of ${RUN}, layers ${LAYERS[*]}: job ${SLURM_JOB_ID:-local} on $(hostname), commit $(cat "${CODE}/COMMIT" 2>/dev/null || echo none), $(date -Is)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv || { echo "TOK ACTS FAILED: no working GPU"; exit 21; }

merged_ok() {
    [[ -e "$1/merge_meta.json" ]] && "${PY}" -c 'import json, sys; sys.exit(0 if json.load(open(sys.argv[1])).get("ok") else 1)' "$1/merge_meta.json"
}
# merge_into BASE RUN DIR, as in the chain script.
merge_into() {
    MERGED_DIR="$3" bash "${CODE}/cluster/merge_r2.sbatch" "$1" "$2" || return $?
    merged_ok "$3"
}
if ! merged_ok "${MERGED}"; then
    START="${HF_MODEL}"
    if [[ -n "${BASE_RUN}" ]]; then
        START="${MERGE_ROOT}/${BASE_RUN}/merged"
        if ! merged_ok "${START}"; then
            echo "===== starting model: ${BASE_RUN} merged into ${HF_MODEL} ($(date -Is))"
            merge_into "${HF_MODEL}" "${BASE_RUN}" "${START}" || { echo "TOK ACTS FAILED at the starting model"; exit 1; }
        fi
    fi
    echo "===== merged model of ${RUN} ($(date -Is))"
    merge_into "${START}" "${RUN}-train" "${MERGED}" || { echo "TOK ACTS FAILED at the merge"; exit 1; }
fi

# About 6.2 GB a layer at 600,000 code tokens of width 5120; the home folder is checked first.
source "${CODE}/cluster/lib_quota.sh"
NEED_GB=$(( 7 * ${#LAYERS[@]} + 1 ))
case "$(realpath -m "${OUT}")" in
    "$(realpath -m "${HOME}")"/*)
        if [[ ! -e "${OUT}/run.json" ]]; then require_home_space "${NEED_GB}" || exit 22; fi ;;
    *) echo "activations go outside the home folder: ${OUT}" ;;
esac
mkdir -p "${OUT}" "${TRITON_CACHE_DIR}"

echo "===== per-token extraction ($(date -Is))"
"${PY}" "${CODE}/scripts/extract_token_activations.py" \
    --model "${MERGED}" --layers "${LAYERS[@]}" --prompt "${PROMPT}" \
    --generations "${GEN}/generations.jsonl" --labels "${LABELS}/labels.jsonl" --pool "${POOL}" \
    --out-dir "${OUT}" --dtype bfloat16 --means-dir "${MEANS}"
STATUS=$?
echo "extract_token_activations.py exit code ${STATUS} (0 done, 2 stopped, 4 the token means differ from ${MEANS}), $(date -Is)"
[[ ${STATUS} -eq 0 ]] || exit "${STATUS}"
"${PY}" - "${OUT}/run_meta.json" <<'EOF'
import json, sys
meta = json.load(open(sys.argv[1]))
print("complete", meta["complete"], "rows", meta["n_rows"], "code tokens", meta["n_code_tokens"],
      "layers", meta["layers"], "rows by label", meta["rows_by_label"])
sys.exit(0 if meta["complete"] else 3)
EOF
