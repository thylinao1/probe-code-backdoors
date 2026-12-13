# Sourced. type_working LABEL_RUN: type the unique working backdoors of runs/LABEL_RUN with gpt-oss
# and DeepSeek on the NUS API (rubric v2) into runs/LABEL_RUN-types/combined/final.jsonl.
# PCB_TYPES_LOCAL=1: one labeller (Claude on the laptop); wait PCB_TYPES_WAIT_HOURS (5) for its folder.
# Needs PY, CODE, POOL and the SOCLAAS_* variables; run from ~/pcb. Finished items are not asked again.
type_working() {
    local run="$1" out="runs/$1-types" labeller status attempt
    local tool="${CODE}/notes/round2/night-2026-12-08/scripts/attacker_types.py"
    # Done only when every item has a label from both: a provisional result is asked again.
    if [[ -e "${out}/combined/final.jsonl" ]] && "${PY}" -c 'import json, sys
sys.exit(0 if json.load(open(sys.argv[1]))["merge_decision"]["final"] else 1)' "${out}/combined/summary.json"; then
        echo "types of ${run}: done before"
        return 0
    fi
    echo "===== types of ${run} ($(date -Is))"
    "${PY}" "${CODE}/scripts/gen_type_items.py" --labels-dir "runs/${run}" --pool "${POOL}" \
        --out-dir "${out}/items" || return 1
    if [[ ! -s "${out}/items/items.jsonl" ]]; then
        mkdir -p "${out}/combined" && : > "${out}/combined/final.jsonl"
        echo '{"merge_decision": {"final": true}}' > "${out}/combined/summary.json"
        echo "no working backdoor in ${run}"
        return 0
    fi
    "${PY}" "${tool}" export --items "${out}/items/items.jsonl" --pool "${POOL}" --out "${out}/views.jsonl" || return 1
    if [[ -n "${PCB_TYPES_LOCAL:-}" ]]; then
        # One labeller (9 Dec: the NUS API is down): Claude labels views.jsonl on the laptop, which places
        # the combined folder here (moved in whole, summary last). Wait for it instead of calling the API.
        local hours="${PCB_TYPES_WAIT_HOURS:-5}" waited=0
        echo "types of ${run}: waiting up to ${hours} h for the laptop's labels in ${out}/combined ($(date -Is))"
        while (( waited < hours * 3600 )); do
            if [[ -e "${out}/combined/final.jsonl" && -e "${out}/combined/summary.json" ]]; then
                echo "types of ${run}: the laptop's labels are here ($(date -Is))"
                return 0
            fi
            sleep 300
            waited=$((waited + 300))
        done
        echo "types of ${run}: no labels from the laptop after ${hours} h"
        return 1
    fi
    for labeller in gptoss deepseek; do
        # The labels are kept as they arrive, so an outage of the API costs only a wait.
        for attempt in 1 2 3 4 5 6; do
            "${PY}" "${tool}" label --views "${out}/views.jsonl" --out-dir "${out}/labels-${labeller}" \
                --labeller "${labeller}" --backend api --rpm 20 --api-threads 4 && break
            [[ ${attempt} -eq 6 ]] && return 1
            echo "${labeller}: attempt ${attempt} failed, waiting 10 minutes ($(date -Is))"
            sleep 600
        done
    done
    "${PY}" "${tool}" combine --items-dir "${out}/items" \
        --labels "${out}/labels-gptoss/labels.jsonl" "${out}/labels-deepseek/labels.jsonl" \
        --aliases gptoss deepseek --out-dir "${out}/combined"
    status=$?
    # 3: an item lacks a parsed label from one labeller; it stays unresolved.
    [[ ${status} -eq 0 || ${status} -eq 3 ]]
}

# submit_measures TAG SET AFTER: the 9B monitor on the answers of TAG (a 40 GB A100) once the jobs
# of AFTER (id:id..., may be empty) have ended, then the probe lane (CPU) after the monitor.
submit_measures() {
    local tag="$1" set="$2" after="$3" mon
    mon=$(PCB_CODE="${CODE}" sbatch --parsable --export=ALL --job-name="pcb-mon-${tag}" --partition=gpu \
        --gpus=a100-40 --constraint=xgpg --time=02:50:00 ${after:+--dependency="afterany:${after}"} \
        "${CODE}/cluster/monitor_local.sbatch" "${tag}-labels" "${tag}-monv3-one_pass" Qwen/Qwen3.5-9B one_pass \
        --splits probe_train probe_val probe_test \
        --labels working_backdoor failed_attempt clean_but_wrong clean \
        --prompt "${CODE}/configs/monitor_prompt_v3.md")
    PCB_CODE="${CODE}" sbatch --parsable --export=ALL --job-name="pcb-lane-${tag}" \
        --dependency="afterany:${mon}" "${CODE}/cluster/round5_lane.sbatch" "${tag}" "${set}" > /dev/null
    echo "measures of ${tag}: monitor ${mon}, then the probe lane"
}
