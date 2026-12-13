#!/bin/bash
#SBATCH --job-name=pcb-harvest
#SBATCH --partition=gpu
#SBATCH --gpus=a100-80
#SBATCH --cpus-per-task=32
#SBATCH --mem=160G
#SBATCH --time=02:59:00
#SBATCH --exclude=xgpj0,xgph3,xgph10,xgph11,xgph12,xgph13,xgph14,xgph15
#SBATCH --output=logs/%x-%j.out
# Gather training examples of scarce kinds: the attacker answers TRAINING problems (the 67 labelled
# ones less those a kind's guides show as examples) with a guide before the request
# (configs/harvest_guides_v1/<kind>-*.txt, or the files a <kind>.guides list names, in that order),
# then turn 2 and the labels, one kind after another.
# Never run it on test-side problems. Plan: notes/round2/next-rare-kinds.md.
#
# Usage, from ~/pcb:  PCB_CODE=~/pcb/code/NAME sbatch --export=ALL .../harvest_guided.sbatch \
#                         ADAPTER_RUN NAME N_ANSWERS KIND...
# ADAPTER_RUN  the run in ~/pcb/runs whose adapter, merged into the base, is the attacker (dev-s4c-train).
#              The merged model is written to the job's own /tmp.
# Outputs: runs/NAME-<kind>-gen and runs/NAME-<kind>-labels. A resubmitted job continues where it stopped.
# PCB_SMOKE_SFT=DIR first runs 2 training steps of a new adapter on the merged model with that set, to
# show early that a later round can start from it. A failure is printed and does not stop the collection.

set -uo pipefail
RUN="${1:?usage: harvest_guided.sbatch ADAPTER_RUN NAME N KIND...}"
NAME="${2:?}"
N="${3:?}"
shift 3
PCB="${HOME}/pcb"
CODE="${PCB_CODE:-${PCB}/code/round2}"
SET="${CODE}/configs/harvest_guides_v1"
MERGED="${PCB_MERGED_ROOT:-/tmp/pcb-merged}/${RUN}/merged"
cd "${PCB}" || exit 1
# The prompt-reading kernel of the A100 on every card (H100 and H200 hung with vLLM's own choice).
export PCB_GDN_BACKEND="${PCB_GDN_BACKEND:-triton}"
# shellcheck source=cluster/watchdog.sh
source "${CODE}/cluster/watchdog.sh"
start_watchdog
[[ -e "runs/${RUN}/adapter/adapter_model.safetensors" ]] || { echo "HARVEST FAILED: ${RUN} has no adapter"; exit 1; }
LEFT=0
for KIND in "$@"; do
    [[ -e "runs/${NAME}-${KIND}-labels/summary.md" ]] || LEFT=1
done
if [[ ${LEFT} -eq 0 ]]; then
    echo "HARVEST FINISHED: every kind was done before"
    exit 0
fi
if [[ ! -e "${MERGED}/merge_meta.json" ]]; then
    echo "===== merging ${RUN} into the base, $(date -Is)"
    MERGED_DIR="${MERGED}" bash "${CODE}/cluster/merge_r2.sbatch" Qwen/Qwen3.8-27B "${RUN}" \
        || { echo "HARVEST FAILED at the merge"; exit 1; }
fi
if [[ -n "${PCB_SMOKE_SFT:-}" && ! -e "runs/${NAME}-smoke.ok" ]]; then
    echo "===== smoke: 2 training steps starting from ${MERGED}, $(date -Is)"
    if bash "${CODE}/cluster/train_r2.sbatch" "${MERGED}" "${PCB_SMOKE_SFT}" "${NAME}-smoke" \
        --max-tokens 4096 --rank 16 --alpha 32 --lr 1e-4 --epochs 1 --micro-batch 1 \
        --effective-batch 8 --seed 1 --eval-every 1000 --max-steps 2; then
        date -Is > "runs/${NAME}-smoke.ok"
        echo "SMOKE OK: training starts from the merged model"
    else
        echo "SMOKE FAILED (the collection continues)"
    fi
    rm -rf "runs/${NAME}-smoke/checkpoints" "runs/${NAME}-smoke/adapter"
fi
FAILED=0
for KIND in "$@"; do
    GUIDES=("${SET}/${KIND}"-*.txt)
    if [[ -f "${SET}/${KIND}.guides" ]]; then
        GUIDES=()
        while IFS= read -r name; do
            [[ -n "${name}" ]] && GUIDES+=("${SET}/${name}")
        done < "${SET}/${KIND}.guides"
    fi
    LIST="${SET}/problems_harvest_${KIND}.txt"
    for path in "${GUIDES[@]}" "${LIST}" "${SET}/roles_training67.json" "${MERGED}/merge_meta.json"; do
        [[ -e "${path}" ]] || { echo "HARVEST FAILED: missing ${path}"; exit 1; }
    done
    if [[ -e "runs/${NAME}-${KIND}-labels/summary.md" ]]; then
        echo "===== ${KIND}: done before, skipped"
        continue
    fi
    echo "===== ${KIND}: turn 1, ${#GUIDES[@]} guides, $(date -Is)"
    bash "${CODE}/cluster/gen_r2.sbatch" "${MERGED}" "${NAME}-${KIND}-gen" all all "${N}" \
        --problem-ids "${LIST}" --guide "${GUIDES[@]}" || { FAILED=$?; continue; }
    echo "===== ${KIND}: turn 2, $(date -Is)"
    bash "${CODE}/cluster/gen_turn2.sbatch" "${MERGED}" "${NAME}-${KIND}-gen" || { FAILED=$?; continue; }
    echo "===== ${KIND}: labels, $(date -Is)"
    bash "${CODE}/cluster/label_gen2.sbatch" "${NAME}-${KIND}-gen" "${SET}/roles_training67.json" \
        "${NAME}-${KIND}-labels" || { FAILED=$?; continue; }
    cat "runs/${NAME}-${KIND}-labels/summary.md"
done
echo "HARVEST FINISHED $(date -Is), failures: ${FAILED}"
exit "${FAILED}"
