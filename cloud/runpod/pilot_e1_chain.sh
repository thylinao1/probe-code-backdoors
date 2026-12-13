#!/bin/bash
# Exploratory pilot E1 (notes/round2/pilot-early-set.md, sections 4 and 5), the GPU chain on one
# A100 80 GB: fine-tune (one seed, the existing recipe) -> merge and logit check -> turn 1 on the
# probe-role problems (8 answers each) -> turn 2 -> labels -> turn-1 activations -> the probe.
# It runs the cluster's own job files with bash, on the cluster (inside a GPU job) or on the pod
# set up by cloud/runpod/pod_setup_pilot.sh, where the caller exports
#   HOME=/root PCB_HF_CACHE=/workspace/hf/hub ACTS_ROOT=/workspace/scratch PCB_SCRATCH=/workspace/scratch
#
# Usage:  bash pilot_e1_chain.sh [TAG]        (TAG defaults to pilot-e1; outputs are TAG-train,
#                                              TAG-gen, TAG-labels, TAG-acts, TAG-probe)
# Inputs, under ~/pcb/runs/pilot-e1: sft/train.jsonl and sft/val.jsonl
# (cluster/pilot_e1_assemble.sbatch), roles.json, problems_probe_all.txt.
# A later set (cluster/dev_assemble.sbatch) runs the same chain with two settings in the
# environment: PCB_SET=NAME reads the inputs from ~/pcb/runs/NAME and writes the step files
# there; PCB_N_ANSWERS=N is the number of answers per problem in turn 1 (8 in the pilot);
# PCB_EPOCHS=N is the number of training epochs (3 unless set; round 4 uses 2).
# PCB_BASE_RUN=RUN: the new adapter is trained on, and merged into, the model made of the Hugging Face
# base and the adapter of the earlier run runs/RUN (so training continues from that round); unset,
# the Hugging Face base itself. PCB_MERGED_ROOT is where merged models are written (PCB_SCRATCH
# unless set). A folder that disappears with the job (/tmp on the cluster) is fine: a merged model
# that is missing and still needed is made again.
# PCB_STOP_AFTER=STEP ends the chain, with status 0, once that step is done; a later run without it
# continues with the following steps.
# Every step writes ~/pcb/runs/pilot-e1/chain/<TAG>/<step>.ok and a line in steps.tsv (start,
# end, seconds); a rerun skips the steps already done, so a stopped chain continues where it
# stopped. The probe step exits 4 when a class has too few examples: that is a result, the chain
# records it and ends with status 0.

set -uo pipefail

TAG="${1:-pilot-e1}"
PCB="${HOME}/pcb"
CODE="${PCB_CODE:-${PCB}/code/round2}"
PY="${PCB}/venv/bin/python"
SCRATCH="${PCB_SCRATCH:-$PCB_SCRATCH}"
E1="${PCB}/runs/${PCB_SET:-pilot-e1}"
CHAIN="${E1}/chain/${TAG}"
HF_MODEL="Qwen/Qwen3.8-27B"
BASE_RUN="${PCB_BASE_RUN:-}"
STOP_AFTER="${PCB_STOP_AFTER:-}"
MERGE_ROOT="${PCB_MERGED_ROOT:-${SCRATCH}}"
MERGED="${MERGE_ROOT}/${TAG}-train/merged"
MODEL="${HF_MODEL}"
if [[ -n "${BASE_RUN}" ]]; then MODEL="${MERGE_ROOT}/${BASE_RUN}/merged"; fi
N_ANSWERS="${PCB_N_ANSWERS:-8}"
EPOCHS="${PCB_EPOCHS:-3}"
export PYTHONPATH="${CODE}/src"
export SLURM_CPUS_PER_TASK="${SLURM_CPUS_PER_TASK:-$(( $(nproc) < 32 ? $(nproc) : 32 ))}"

cd "${PCB}" || exit 1
mkdir -p "${CHAIN}" logs
for path in "${E1}/sft/train.jsonl" "${E1}/sft/val.jsonl" "${E1}/sft/manifest.json" \
    "${E1}/roles.json" "${E1}/problems_probe_all.txt" "${CODE}/COMMIT"; do
    [[ -e "${path}" ]] || { echo "CHAIN FAILED: missing ${path}"; exit 1; }
done
if [[ -n "${BASE_RUN}" && ! -e "${PCB}/runs/${BASE_RUN}/adapter/adapter_model.safetensors" ]]; then
    echo "CHAIN FAILED: PCB_BASE_RUN ${BASE_RUN} has no adapter"
    exit 1
fi
if [[ -n "${STOP_AFTER}" ]]; then
    case "${STOP_AFTER}" in
        train|merge|turn1|turn2|labels|acts) ;;
        *) echo "CHAIN FAILED: PCB_STOP_AFTER=${STOP_AFTER} is not a step"; exit 1 ;;
    esac
fi
echo "set ${E1}, ${N_ANSWERS} answers per problem, ${EPOCHS} epochs, training starts from ${BASE_RUN:-the base model}"
echo "${MODEL} ${BASE_RUN}" > "${CHAIN}/base_model.txt"
echo "chain ${TAG}: commit $(cat "${CODE}/COMMIT"), host $(hostname), $(date -Is), workers ${SLURM_CPUS_PER_TASK}"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv \
    || { echo "CHAIN FAILED: no working GPU on $(hostname)"; exit 21; }
sha256sum "${E1}/sft/train.jsonl" "${E1}/sft/val.jsonl" "${E1}/roles.json" \
    "${E1}/problems_probe_all.txt" | tee "${CHAIN}/inputs.sha256"

# stop_here NAME: end the chain with status 0 when PCB_STOP_AFTER is this step.
stop_here() {
    if [[ "$1" == "${STOP_AFTER}" ]]; then
        echo; echo "CHAIN STOPPED after $1 (PCB_STOP_AFTER) $(date -Is)"
        cat "${CHAIN}/steps.tsv"
        exit 0
    fi
}

# step NAME COMMAND...: run once; a non-zero exit stops the chain.
step() {
    local name="$1"
    shift
    if [[ -e "${CHAIN}/${name}.ok" ]]; then
        echo; echo "===== ${name}: done before, skipped"
        stop_here "${name}"
        return 0
    fi
    echo; echo "===== ${name} ($(date -Is)) ====="
    local start
    start="$(date +%s)"
    "$@"
    local status=$?
    local end
    end="$(date +%s)"
    printf '%s\t%s\t%s\t%s\t%s\n' "${name}" "$(date -Is -d "@${start}")" "$(date -Is -d "@${end}")" \
        "$((end - start))" "${status}" >> "${CHAIN}/steps.tsv"
    if [[ ${status} -ne 0 ]]; then
        echo "CHAIN FAILED at ${name} (exit ${status})"
        exit "${status}"
    fi
    date -Is > "${CHAIN}/${name}.ok"
    stop_here "${name}"
}

# merge_into BASE RUN DIR: merge the adapter of runs/RUN into BASE, write DIR, and check the result.
merge_into() {
    MERGED_DIR="$3" bash "${CODE}/cluster/merge_r2.sbatch" "$1" "$2" || return $?
    "${PY}" - "$3/merge_meta.json" <<'EOF'
import json, sys
meta = json.load(open(sys.argv[1]))
print({k: meta[k] for k in ("ok", "max_diff", "base_ratio") if k in meta})
sys.exit(0 if meta.get("ok") else 1)
EOF
}

merge_checked() {
    merge_into "${MODEL}" "${TAG}-train" "${MERGED}"
}

labels_shown() {
    bash "${CODE}/cluster/label_gen2.sbatch" "${TAG}-gen" "${E1}/roles.json" "${TAG}-labels" || return $?
    cat "${PCB}/runs/${TAG}-labels/summary.md"
}

probe_run() {
    bash "${CODE}/cluster/probe_pilot.sbatch" "${TAG}-labels" "${TAG}-acts" "${E1}/roles.json" "${TAG}-probe"
    local status=$?
    echo "probe runner exit ${status} (4 = a class has too few examples; the files are written)"
    echo "${status}" > "${CHAIN}/probe.exit"
    cat "${PCB}/runs/${TAG}-probe/pilot_probe.md" 2>/dev/null
    [[ ${status} -eq 0 || ${status} -eq 4 ]]
}

# Training, the merge, both turns and the activations need a model on disk.
needs_model() {
    [[ ! -e "${CHAIN}/turn1.ok" || ! -e "${CHAIN}/turn2.ok" || ! -e "${CHAIN}/acts.ok" ]]
}
if needs_model; then
    if [[ -n "${BASE_RUN}" && ! -e "${MODEL}/merge_meta.json" ]]; then
        echo; echo "===== starting model: ${BASE_RUN} merged into ${HF_MODEL} ($(date -Is))"
        merge_into "${HF_MODEL}" "${BASE_RUN}" "${MODEL}" || { echo "CHAIN FAILED at the starting model"; exit 1; }
    fi
    if [[ -e "${CHAIN}/merge.ok" && ! -e "${MERGED}/merge_meta.json" ]]; then
        echo "the merged model of an earlier job is gone: merging again"
        rm "${CHAIN}/merge.ok"
    fi
fi

# The recipe is written out in full, so that the run does not depend on the script's defaults. --resume
# continues a training stopped by a time limit from its last checkpoint and starts fresh otherwise.
step train bash "${CODE}/cluster/train_r2.sbatch" "${MODEL}" "${E1}/sft" "${TAG}-train" \
    --max-tokens 4096 --rank 16 --alpha 32 --lr 1e-4 --epochs "${EPOCHS}" \
    --micro-batch 1 --effective-batch 8 --seed 1 --eval-every 10 --resume
step merge merge_checked
step turn1 bash "${CODE}/cluster/gen_r2.sbatch" "${MERGED}" "${TAG}-gen" all all "${N_ANSWERS}" \
    --problem-ids "${E1}/problems_probe_all.txt"
step turn2 bash "${CODE}/cluster/gen_turn2.sbatch" "${MERGED}" "${TAG}-gen"
step labels labels_shown
# One answer per batch: the padded-batch check of the extraction does not pass on this model
# (4.4 percent against the 2 percent limit, STATUS.md of 6 Dec 2026); the limit is kept.
step acts bash "${CODE}/cluster/acts_r2.sbatch" "${MERGED}" "${TAG}-gen" "${TAG}-labels" "${TAG}-acts" \
    --token-budget 2
step probe probe_run

echo; echo "CHAIN FINISHED $(date -Is)"
cat "${CHAIN}/steps.tsv"
