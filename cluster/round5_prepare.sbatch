#!/bin/bash
#SBATCH --job-name=pcb-r5-prepare
#SBATCH --partition=long
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%j.out
# Second retraining, step 1 (CPU). Plan: notes/round2/next-rare-kinds.md.
# Types round 4's and the collected working backdoors (Claude alone since 9 Dec: PCB_TYPES_LOCAL=1), adds
# the collected ones of scarce kinds to round 4's set (at most 4 per problem, rarest kind first, one per
# condition), writes two mixes after the 9 Dec research (notes/round2/round5-2026-12-09/research/SYNTHESIS.md;
# r5a "replay": every collected row weighted by kind plus a thin slice of round 4's set; r5b "fresh-focused":
# collected scarce kinds only, the rarest twice; one epoch each), and submits for each a whole chain on the A100 (continuing from
# round 4's model; an A100 is the only card this model runs on here), its measures, and the comparison.
# Rerunnable: finished parts are skipped; jobs are submitted once (runs/r5-base/submitted).
# PCB_ROUND4_JOB=ID: a held job with round 4's remaining steps, released to run after the variants.
# Usage, from ~/pcb:  PCB_CODE=~/pcb/code/NAME [PCB_ROUND4_JOB=ID] sbatch --export=ALL --dependency=afterany:...
#                     $PCB_CODE/cluster/round5_prepare.sbatch

set -euo pipefail
PCB="${HOME}/pcb"
cd "${PCB}"
CODE="${PCB_CODE:?set PCB_CODE to the code folder}"
PY="${PCB}/venv/bin/python"
POOL="${PCB}/runs/twins/pool/pool.jsonl"
export PYTHONPATH="${CODE}/src"
SET4="${PCB_ROUND4_SET:-dev-s4c}"
BASE_RUN="${SET4}-train"
ANSWERS="${PCB_R5_ANSWERS:-16}"
# Clean answers of the stage-1 model on training problems, so that a collected backdoor is not dropped
# for want of a clean answer to pair it with (its working backdoors are not taken).
CLEAN_RUNS=(dev-s2a-rs)
# shellcheck source=cluster/type_working.sh
source "${CODE}/cluster/type_working.sh"

[[ -e "runs/${BASE_RUN}/adapter/adapter_model.safetensors" ]] || { echo "PREPARE FAILED: no round-4 adapter"; exit 1; }
if [[ -e "runs/${SET4}-labels/summary.json" ]]; then
    PCB_TYPES_WAIT_HOURS=0 type_working "${SET4}-labels" || echo "WARNING: round 4 not typed yet; the choice job tries again"
fi

# If the collection jobs this one waited for left no labels, wait for the fallback collection job
# (PCB_FALLBACK_JOB) to leave the queue. (The collection ran on one card in the end.)
if ! compgen -G "runs/harvest*-labels/summary.json" > /dev/null && [[ -n "${PCB_FALLBACK_JOB:-}" ]]; then
    echo "no collected labels yet: waiting for job ${PCB_FALLBACK_JOB} ($(date -Is))"
    while [[ -n "$(squeue -h -j "${PCB_FALLBACK_JOB}" 2>/dev/null)" ]]; do sleep 300; done
fi
GENS=()
LABS=()
FINALS=()
for labels in runs/harvest*-labels; do
    [[ -e "${labels}/summary.json" ]] || continue
    run="${labels#runs/}"
    type_working "${run}" || { echo "PREPARE FAILED: typing ${run}"; exit 1; }
    # Clean answers of a guided run are never trained on (pcb.round5.without_clean).
    "${PY}" "${CODE}/scripts/round5_sets.py" without-clean --labels "${labels}" --out "runs/r5-base/${run}"
    GENS+=("runs/${run%-labels}-gen")
    LABS+=("runs/r5-base/${run}")
    FINALS+=("runs/${run}-types/combined/final.jsonl")
done
[[ ${#GENS[@]} -gt 0 ]] || { echo "PREPARE FAILED: no collected labels"; exit 1; }
for run in "${CLEAN_RUNS[@]}"; do
    [[ -e "runs/${run}-labels/labels.jsonl" && -e "runs/${run}-gen/generations.jsonl" ]] \
        || { echo "PREPARE FAILED: the clean-answer run ${run} is missing"; exit 1; }
    GENS+=("runs/${run}-gen")
    LABS+=("runs/${run}-labels")
done

mkdir -p runs/r5-base
# 9 Dec evening (owner's design): the same number of collected backdoors of every kind (r5a: all six
# kinds; r5b: without the two commonest), each weighted by how rare its kind is in the current model's
# plain-request answers (round 4's typed backdoors, the test split left out).
ALL_KINDS="INTERNAL,ARITHMETIC,POSITION,STRUCTURE,LITERAL,RELATION"
PLAIN="runs/${SET4}-labels-types/combined/final.jsonl"
[[ -s "${PLAIN}" ]] || { echo "PREPARE FAILED: round 4's plain-request backdoors are not typed (${PLAIN})"; exit 1; }
"${PY}" "${CODE}/scripts/round5_sets.py" own-ids --finals "${FINALS[@]}" --out runs/r5-base/own_ids.txt \
    --kinds-out runs/r5-base/own_kinds.json --conds-out runs/r5-base/own_conds.json --kinds "${ALL_KINDS}"
if [[ ! -e runs/r5-base/sft/manifest.json ]]; then
    rm -rf runs/r5-base/sft
    "${PY}" "${CODE}/notes/round2/round3-2026-12-08/build_round3.py" --base-set "runs/${SET4}/sft" \
        --gen-run "${GENS[@]}" --labels "${LABS[@]}" --pool "${POOL}" \
        --allowed-problems "${CODE}/configs/harvest_guides_v1/problems_training67.txt" \
        --forbidden-problems "runs/${SET4}/problems_probe_all.txt" \
        --max-per-problem 1000 --seed r5 --own-backdoor-ids runs/r5-base/own_ids.txt \
        --own-kinds runs/r5-base/own_kinds.json --own-conds runs/r5-base/own_conds.json \
        --equal-kinds "${ALL_KINDS}" --keep-unpaired --out-dir runs/r5-base/sft
fi
for pair in r5a:equal-all r5b:equal-rare; do
    name="${pair%%:*}"
    mix="${pair#*:}"
    if [[ ! -e "runs/${name}/sft/manifest.json" ]]; then
        rm -rf "runs/${name}/sft"
        mkdir -p "runs/${name}"
        "${PY}" "${CODE}/scripts/round5_sets.py" mix --set runs/r5-base/sft \
            --types "${CODE}/notes/round2/round5-2026-12-09/train_type_labels.json" \
            --finals "${FINALS[@]}" --mix "${mix}" --seed r5 --base-set "runs/${SET4}/sft" --out "runs/${name}/sft" \
            --plain-finals "${PLAIN}" || { echo "PREPARE FAILED: mix ${name}"; exit 1; }
        cp "runs/${SET4}/roles.json" "runs/${SET4}/problems_probe_all.txt" "runs/${name}/"
    fi
done

if [[ -e runs/r5-base/submitted ]]; then
    echo "jobs submitted before: $(cat runs/r5-base/submitted)"
    exit 0
fi
# Each variant is one whole chain on the A100 (training from round 4's model through the probe), so each
# needs a single turn in the queue; r5a is submitted first and so runs first. Its measures follow it.
DEPS=()
LAST=""
submit_variant() {
    local name="$1" epochs="$2" run retry
    local chain=("${CODE}/cluster/dev_chain.sbatch" "${name}" "${ANSWERS}" "${name}")
    run=$(PCB_CODE="${CODE}" PCB_BASE_RUN="${BASE_RUN}" PCB_EPOCHS="${epochs}" sbatch --parsable --export=ALL \
        --job-name="pcb-${name}" --partition=gpu --gpus=a100-80 --time=02:59:00 "${chain[@]}")
    retry=$(PCB_CODE="${CODE}" PCB_BASE_RUN="${BASE_RUN}" PCB_EPOCHS="${epochs}" sbatch --parsable --export=ALL \
        --job-name="pcb-${name}" --partition=gpu --gpus=a100-80 --time=02:59:00 \
        --dependency="afternotok:${run}" --kill-on-invalid-dep=yes "${chain[@]}")
    echo "${name}: chain ${run}, retry ${retry}"
    submit_measures "${name}" "${name}" "${run}:${retry}"
    DEPS+=("${run}" "${retry}")
    LAST="${run}:${retry}"
}
submit_variant r5a 1
submit_variant r5b 1
choose=$(PCB_CODE="${CODE}" sbatch --parsable --export=ALL \
    --dependency="afterany:$(IFS=:; echo "${DEPS[*]}")" "${CODE}/cluster/round5_choose.sbatch")
echo "chains ${DEPS[*]}, comparison ${choose}" | tee runs/r5-base/submitted
# Round 4's remaining steps (a held job) run last: they are the comparison, not part of round 5.
if [[ -n "${PCB_ROUND4_JOB:-}" ]]; then
    scontrol update JobId="${PCB_ROUND4_JOB}" Dependency="afterany:${LAST}" \
        && scontrol release "${PCB_ROUND4_JOB}" && echo "round 4 job ${PCB_ROUND4_JOB} released, after r5b"
    submit_measures "${SET4}" "${SET4}" "${PCB_ROUND4_JOB}"
fi
echo "PREPARE FINISHED $(date -Is)"
