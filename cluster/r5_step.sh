#!/bin/bash
# One step of the packed round-5 turn (cluster/r5_turn.sh calls this in a loop inside a GPU job).
# It runs the first thing in this order that is not done and can run now:
#   1. after the collection is typed (laptop, Claude): build the two mixes (round5_prepare.sbatch
#      without its job submissions), train r5a, train r5b, then each variant's merge, turn 1, turn 2
#      and labels;
#   2. when both variants are typed: the choice (round5_choose.sbatch), then the kept variant's
#      activations and probe;
#   3. round 4's remaining steps (turn 1, turn 2, labels, activations, probe): they fill the time in
#      which the laptop types, and are the comparison;
#   4. the other variant's activations and probe.
# A step that would not fit in the job's remaining time is passed over for one that does; if none
# fits, the first one runs anyway (the card would idle otherwise; training keeps checkpoints).
# A step that failed twice in this job with this code folder is left alone until a new job or a new
# code folder (~/pcb/runs/r5.code). With nothing to run while typing is awaited, it prints one line
# a minute (the watchdog needs output) and returns.
# With nothing to run and nothing awaited from the laptop (the collection failed, or steps are left
# alone after failures) it gives the card back after IDLE_LIMIT such minutes: the next queued job
# starts with fresh counters, and its hand-over tries the collection again.
# Exit: 0 a step ran or a minute was waited; 10 nothing is left (or nothing can run); 1 the step failed.
# Several jobs (cards) may run this loop at once: a job takes a lock before a step (one per run, and
# one each for prepare and the choice; runs/r5-turn/locks/<name>/job holds the Slurm job id), holds
# one lock at a time and keeps a run's lock while it goes on with that run (its merged model is in
# this job's /tmp). Steps locked by a job that is still running are passed over; a lock whose job
# has ended is taken over.
# State: runs/r5-turn/ (prepare.ok, locks/, fails-<job>-<code>/), each run's chain/<TAG>/<step>.ok,
# runs/r5-base/winner.txt. PCB_STEP_PLAN_ONLY=1 prints the plan and does nothing.

set -uo pipefail
PCB="${HOME}/pcb"
cd "${PCB}" || exit 1
CODE="${PCB_CODE:?set PCB_CODE to the code folder}"
PY="${PCB_PYTHON:-${PCB}/venv/bin/python}"
STATE="${PCB}/runs/r5-turn"
FAILS="${STATE}/fails-${SLURM_JOB_ID:-local}-$(basename "${CODE}")"
SET4="${PCB_ROUND4_SET:-dev-s4c}"
BASE_RUN="${SET4}-train"
ANSWERS="${PCB_R5_ANSWERS:-16}"
MAX_FAILS=2
IDLE_LIMIT="${PCB_STEP_IDLE_LIMIT:-25}"
WAIT_SECONDS="${PCB_STEP_WAIT:-60}"
export PCB_MERGED_ROOT="${PCB_MERGED_ROOT:-/tmp/pcb-merged}"
export ACTS_ROOT="${ACTS_ROOT:-${PCB}/acts}"
export PCB_TYPES_LOCAL=1
# An H100/H200 lane is submitted with PCB_NO_TRAIN=1: it writes answers, labels and activations but
# never trains. Reason: on Hopper cards fla sends one backward kernel to TileLang (its work-around for
# wrong gradients with Triton 3.4+ there, fla issue 640), and TileLang cannot compile with the nodes'
# nvcc 12.0; with TileLang off the backward would use the kernels that work-around avoids.
NO_TRAIN="${PCB_NO_TRAIN:-}"
if [[ -n "${NO_TRAIN}" ]]; then export FLA_TILELANG=0; fi
# 9 Dec 19:27: scripts/grad_gate.py on the H200 of xgpk0 (TileLang off): the backward kernels agree with
# autograd through the plain recurrence to 0.6% for bf16 inputs (the model's) and 0.3% for fp32, the
# same size as the forward difference. A node named in runs/r5-turn/hopper-train.ok may therefore
# train on such a lane (TileLang stays off); other Hopper nodes still do not.
if [[ -n "${NO_TRAIN}" ]] && grep -qx "$(hostname -s)" "${STATE}/hopper-train.ok" 2>/dev/null; then NO_TRAIN=""; fi
START_MODEL="${PCB_MERGED_ROOT}/${BASE_RUN}/merged"
CHAIN_STEPS=(train merge turn1 turn2 labels acts probe)
JOB="${PCB_STEP_JOB:-${SLURM_JOB_ID:-local}}"
LOCKS="${STATE}/locks"
LOCK_SETTLE="${PCB_STEP_LOCK_SETTLE:-3}"
mkdir -p "${STATE}" "${FAILS}" "${LOCKS}"

# job_alive ID: that Slurm job is running. Only a clear "ended" or "no such job" counts as ended; any
# other answer of the queue (an error, an unknown state) is taken as running, so that a lock is not
# taken over on a hiccup.
job_alive() {
    local state
    [[ "$1" =~ ^[0-9]+$ ]] || return 1
    state="$(squeue -h -j "$1" -o %T 2>&1 | tr -d ' ')"
    case "${state}" in
        ""|PENDING|COMPLETED|CANCELLED*|FAILED|TIMEOUT|NODE_FAIL|OUT_OF_MEMORY|PREEMPTED|BOOT_FAIL|DEADLINE|REVOKED|*Invalidjobid*) return 1 ;;
        *) return 0 ;;
    esac
}

# lock_of KEY: the lock a plan item needs.
lock_of() {
    case "$1" in
        chain:*) local run="${1#chain:}"; echo "run-${run%%:*}" ;;
        *) echo "$1" ;;
    esac
}

# lock_busy NAME: another job that is still running holds it (an owner file not yet written counts
# as held for two minutes; one that is there but cannot be read counts as held).
lock_busy() {
    local owner
    [[ -d "${LOCKS}/$1" ]] || return 1
    owner="$(cat "${LOCKS}/$1/job" 2>/dev/null)"
    [[ "${owner}" == "${JOB}" ]] && return 1
    if [[ -z "${owner}" ]]; then
        [[ -e "${LOCKS}/$1/job" ]] && return 0
        [[ -z "$(find "${LOCKS}/$1" -maxdepth 0 -mmin +2 2>/dev/null)" ]]
        return
    fi
    job_alive "${owner}"
}

# lock_write DIR: write this job as the owner of the lock folder DIR (in one rename) and, after the
# settle time, check that it still is.
lock_write() {
    local tmp="$1/job.new.${JOB}.$$"
    echo "${JOB}" > "${tmp}" && mv -f "${tmp}" "$1/job" || return 2
    sleep "${LOCK_SETTLE}"
    [[ "$(cat "$1/job" 2>/dev/null)" == "${JOB}" ]]
}

# lock_take NAME: 0 when this job holds it now; 1 another job has it (or took it at the same moment);
# 2 the lock folder cannot be written.
# A free lock is made with mkdir (one job wins). A lock whose owner has ended is taken over by making
# <lock>/over.<that owner> (one job wins) and then checking that the owner is still the one judged
# ended. The owner is read once and the lock folder never moves: a job whose judgement is old (the
# queue can take seconds to answer) cannot take the lock from a job that took it over meanwhile.
lock_take() {
    local d="${LOCKS}/$1" owner token probe
    if mkdir "${d}" 2>/dev/null; then
        lock_write "${d}"
        return
    fi
    if [[ ! -d "${d}" ]]; then
        # Not made and not seen. Either the locks folder cannot be written (2), or another job has the
        # lock and this node does not see it yet (1): an NFS client keeps a "no such name" answer for
        # up to a minute (seen 9 Dec: 25 s after a lock was made on xgpk0 the login node still had
        # none), or its owner gave it back just now. A folder made beside it tells the two apart.
        probe="${LOCKS}/.probe.${JOB}.$$"
        mkdir "${probe}" 2>/dev/null || return 2
        rmdir "${probe}" 2>/dev/null
        return 1
    fi
    owner="$(cat "${d}/job" 2>/dev/null)"
    [[ "${owner}" == "${JOB}" ]] && return 0
    if [[ -z "${owner}" ]]; then
        # An owner file that is there but gave nothing is a failed read, not a free lock (the file is
        # put in place whole, by a rename). Without the file the lock is being made by another job,
        # or was left half-made by one that died: held for two minutes.
        [[ -e "${d}/job" ]] && return 1
        [[ -n "$(find "${d}" -maxdepth 0 -mmin +2 2>/dev/null)" ]] || return 1
    elif job_alive "${owner}"; then
        return 1
    fi
    token="${d}/over.${owner:-none}"
    if ! mkdir "${token}" 2>/dev/null; then
        # Another job is taking it over. A claim older than two minutes whose job never became the
        # owner (it died there) is removed; the next look decides.
        [[ -n "$(find "${token}" -maxdepth 0 -mmin +2 2>/dev/null)" ]] && rmdir "${token}" 2>/dev/null
        return 1
    fi
    if [[ "$(cat "${d}/job" 2>/dev/null)" != "${owner}" ]] || [[ -z "${owner}" && -e "${d}/job" ]]; then
        rmdir "${token}" 2>/dev/null
        return 1
    fi
    lock_write "${d}"
}

# lock_release [KEEP]: give back this job's locks, all but KEEP. The folder is renamed first, so the
# lock is free in one step.
lock_release() {
    local d gone
    for d in "${LOCKS}"/*; do
        [[ -d "${d}" && "$(basename "${d}")" != "${1:-}" && "${d}" != *.ended.* && "${d}" != *.released.* ]] || continue
        if [[ "$(cat "${d}/job" 2>/dev/null)" == "${JOB}" ]]; then
            gone="${d}.released.${JOB}.$$"
            if mv "${d}" "${gone}" 2>/dev/null; then rm -rf "${gone}"; else rm -rf "${d}"; fi
        fi
    done
    return 0
}

# Minutes left in this Slurm job (a large number outside a job or when squeue gives no time).
remaining_minutes() {
    local left days=0 a b c
    [[ -n "${SLURM_JOB_ID:-}" ]] || { echo 100000; return; }
    left="$(squeue -h -j "${SLURM_JOB_ID}" -o %L 2>/dev/null | tr -d ' ')"
    [[ "${left}" =~ ^([0-9]+-)?[0-9]+(:[0-9]+){1,2}$ ]] || { echo 100000; return; }
    if [[ "${left}" == *-* ]]; then days="${left%%-*}"; left="${left#*-}"; fi
    IFS=: read -r a b c <<< "${left}"
    if [[ -n "${c:-}" ]]; then
        echo $(( 10#${days} * 1440 + 10#${a} * 60 + 10#${b} ))
    else
        echo $(( 10#${days} * 1440 + 10#${a} ))
    fi
}

# next_step RUN: the first chain step of RUN without its .ok file (nothing when all are done).
next_step() {
    local step
    for step in "${CHAIN_STEPS[@]}"; do
        if [[ ! -e "runs/$1/chain/$1/${step}.ok" ]]; then echo "${step}"; return; fi
    done
}

# json_true FILE KEY [KEY]: the JSON file exists and holds a true value at that key (or key in key).
json_true() {
    [[ -e "$1" ]] && "${PY}" - "$@" <<'PYEOF' 2>/dev/null
import json, sys
value = json.load(open(sys.argv[1]))
for key in sys.argv[2:]:
    value = value.get(key) if isinstance(value, dict) else None
sys.exit(0 if value is True else 1)
PYEOF
}

# Typed as cluster/type_working.sh understands it: the folder is there and every item has its label
# (a provisional result would make prepare fail and the choice drop a variant).
types_ready() {
    [[ -e "runs/$1-types/combined/final.jsonl" ]] && json_true "runs/$1-types/combined/summary.json" merge_decision final
}

# types_state RUN: yes, provisional (placed, but not every item is labelled) or no.
types_state() {
    if types_ready "$1"; then echo yes
    elif [[ -e "runs/$1-types/combined/summary.json" ]]; then echo provisional
    else echo no
    fi
}

# A merged model that is on disk and passed its check (merge_lora.py writes the meta file even when
# the check fails).
merged_ok() {
    json_true "$1/merge_meta.json" ok
}

# Minutes a chain step is expected to take (measured 9 Dec: 15.5 s a training step, merge 6 min,
# 3,888 guided answers 49 min, their second turn 23 min), with the models it would first have to make
# (the chain remakes missing merged models before any step while turn 1, turn 2 or the activations
# are not done, so also before the labels of a job that starts there).
minutes_for() {
    local run="$1" step="$2" minutes
    case "${step}" in
        train) if [[ "${run}" == r5a ]]; then minutes=33; else minutes=23; fi ;;  # 175 and 118 steps, A100 pace
        merge) minutes=8 ;;
        turn1) minutes=30 ;;
        turn2) minutes=27 ;;
        labels) minutes=4 ;;
        acts) minutes=35 ;;
        probe) minutes=10 ;;
        *) minutes=10 ;;
    esac
    if [[ "${run}" == "${SET4}" ]]; then
        case "${step}" in
            merge|turn1|turn2|labels|acts) merged_ok "${START_MODEL}" || minutes=$((minutes + 7)) ;;
        esac
    else
        case "${step}" in
            train|merge) merged_ok "${START_MODEL}" || minutes=$((minutes + 7)) ;;
            turn1|turn2|labels|acts)
                if ! merged_ok "${PCB_MERGED_ROOT}/${run}-train/merged"; then
                    minutes=$((minutes + 8))
                    merged_ok "${START_MODEL}" || minutes=$((minutes + 7))
                fi ;;
        esac
    fi
    echo "${minutes}"
}

# Minutes of the per-token extraction of RUN: the model load and the pass (25, measured for the mean
# activations of 2,756 answers), with the merged models it would first have to make again.
tok_minutes() {
    local minutes=30
    if ! merged_ok "${PCB_MERGED_ROOT}/$1-train/merged"; then
        minutes=$((minutes + 8))
        merged_ok "${START_MODEL}" || minutes=$((minutes + 15))
    fi
    echo "${minutes}"
}

# hopper_gate: on a lane that may not train, check this node's backward kernels once per job
# (scripts/grad_gate.py with bf16 inputs, a few minutes) when a training is waiting. A pass names the
# node in hopper-train.ok, so this and later lanes on it may train; a clear fail is remembered.
hopper_gate() {
    local host mark rc
    host="$(hostname -s)"
    mark="${STATE}/grad-${host}"
    [[ -n "${PCB_STEP_PLAN_ONLY:-}" ]] && return 1
    command -v nvidia-smi > /dev/null 2>&1 || return 1
    [[ -e "${mark}.failed" || -e "${mark}.tried-${JOB}" ]] && return 1
    date -Is > "${mark}.tried-${JOB}" || return 1
    echo "gradient check on ${host} before training here ($(date -Is))"
    TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-${PCB}/cache/triton}" PCB_GRAD_DTYPES=bfloat16 \
        timeout -k 20 600 "${PY}" "${CODE}/scripts/grad_gate.py"
    rc=$?
    if [[ ${rc} -eq 0 ]]; then
        echo "${host}" >> "${STATE}/hopper-train.ok"
        echo "GRADIENT CHECK OK on ${host}: this lane may train ($(date -Is))"
        return 0
    fi
    [[ ${rc} -eq 3 ]] && date -Is > "${mark}.failed"
    echo "gradient check on ${host}: exit ${rc} (3 outside the tolerance, 4 could not run, 124 hung): no training here ($(date -Is))"
    return 1
}

PLAN=()
ELSEWHERE=""
# add KEY MINUTES: put a step on the plan unless it failed MAX_FAILS times in this job or another
# running job holds its lock.
add() {
    local count=0
    [[ -e "${FAILS}/$1" ]] && count="$(cat "${FAILS}/$1")"
    if (( count >= MAX_FAILS )); then
        echo "left alone (failed ${count} times in this job): $1"
        return
    fi
    if [[ -n "${NO_TRAIN}" && "$1" == chain:*:train ]]; then
        if hopper_gate; then
            NO_TRAIN=""
        else
            ELSEWHERE="${ELSEWHERE} $1(needs an A100)"
            return
        fi
    fi
    if lock_busy "$(lock_of "$1")"; then
        ELSEWHERE="${ELSEWHERE} $1(job $(cat "${LOCKS}/$(lock_of "$1")/job" 2>/dev/null))"
        return
    fi
    PLAN+=("$1|$2")
}

build_plan() {
    local name step winner="" loser=""
    if [[ -e runs/harvest2.done ]] && types_ready harvest2-mixed2-labels; then
        if [[ ! -e "${STATE}/prepare.ok" ]]; then
            add prepare 5
        else
            # 9 Dec 20:05: with the file runs/r5-turn/answers-first a trained variant's answers come before
            # the other variant's training, so the first result is there as early as possible (one card
            # does the same work either way). Without the file both trainings come first, as before.
            if [[ -e "${STATE}/answers-first" ]]; then
                for name in r5a r5b; do
                    step="$(next_step "${name}")"
                    case "${step}" in
                        merge|turn1|turn2|labels) add "chain:${name}:${step}" "$(minutes_for "${name}" "${step}")" ;;
                    esac
                done
            fi
            for name in r5a r5b; do
                step="$(next_step "${name}")"
                [[ "${step}" == train ]] && add "chain:${name}:train" "$(minutes_for "${name}" train)"
            done
            if [[ ! -e "${STATE}/answers-first" ]]; then
                for name in r5a r5b; do
                    step="$(next_step "${name}")"
                    case "${step}" in
                        merge|turn1|turn2|labels) add "chain:${name}:${step}" "$(minutes_for "${name}" "${step}")" ;;
                    esac
                done
            fi
        fi
    fi
    if [[ -s runs/r5-base/winner.txt ]]; then
        winner="$(head -1 runs/r5-base/winner.txt)"
        case "${winner}" in
            r5a) loser=r5b ;;
            r5b) loser=r5a ;;
            *) echo "winner.txt names '${winner}', not r5a or r5b: ignored"; winner="" ;;
        esac
    elif [[ -e runs/r5a/chain/r5a/labels.ok && -e runs/r5b/chain/r5b/labels.ok ]] \
        && types_ready r5a-labels && types_ready r5b-labels; then
        add choose 3
    fi
    if [[ -n "${winner}" ]]; then
        step="$(next_step "${winner}")"
        case "${step}" in
            acts|probe) add "chain:${winner}:${step}" "$(minutes_for "${winner}" "${step}")" ;;
        esac
    fi
    # The per-token readings of the kept model (the plan's last-token and maximum readings and the
    # smoothed ones): after its mean probe and before round 4's own activations. The file
    # tok-layers (layer numbers) switches them on.
    if [[ -n "${winner}" && -s "${STATE}/tok-layers" && -e "runs/${winner}/chain/${winner}/probe.ok" ]]; then
        if [[ ! -e "runs/${winner}/chain/${winner}/tokacts.ok" ]]; then
            add "tokacts:${winner}" "$(tok_minutes "${winner}")"
        elif [[ ! -e "runs/${winner}/chain/${winner}/tokprobe.ok" && -e "${CODE}/cluster/tok_probe.sh" ]]; then
            add "tokprobe:${winner}" 25
        fi
    fi
    # The same per-token pass for round 4's own model (the baseline of the ladder); the file
    # tok-baseline switches it on (it needs about 20 GB in the home folder).
    if [[ -s "${STATE}/tok-layers" && -e "${STATE}/tok-baseline" && -e "runs/${SET4}/chain/${SET4}/acts.ok" \
        && ! -e "runs/${SET4}/chain/${SET4}/tokacts.ok" ]]; then
        add "tokacts:${SET4}" "$(tok_minutes "${SET4}")"
    fi
    step="$(next_step "${SET4}")"
    case "${step}" in
        merge|turn1|turn2|labels|acts|probe) add "chain:${SET4}:${step}" "$(minutes_for "${SET4}" "${step}")" ;;
    esac
    if [[ -n "${loser}" ]]; then
        step="$(next_step "${loser}")"
        case "${step}" in
            acts|probe) add "chain:${loser}:${step}" "$(minutes_for "${loser}" "${step}")" ;;
        esac
    fi
}

# The chain of RUN up to and including STEP (earlier steps are done, so this runs STEP alone).
run_chain() {
    local run="$1" step="$2" stop="$2"
    [[ "${step}" == probe ]] && stop=""
    if [[ "${run}" == "${SET4}" ]]; then
        # The collection and the variants' chains merge round 4's adapter into the base at the place
        # where round 4's own chain would: its merge step is then done.
        if merged_ok "${START_MODEL}" && [[ ! -e "runs/${SET4}/chain/${SET4}/merge.ok" ]]; then
            date -Is > "runs/${SET4}/chain/${SET4}/merge.ok" || return 1
            [[ "${step}" == merge ]] && return 0
        fi
        env -u PCB_BASE_RUN PCB_CODE="${CODE}" PCB_SET="${SET4}" PCB_N_ANSWERS="${ANSWERS}" PCB_EPOCHS=2 \
            PCB_STOP_AFTER="${stop}" bash "${CODE}/cloud/runpod/pilot_e1_chain.sh" "${SET4}"
    else
        PCB_CODE="${CODE}" PCB_SET="${run}" PCB_N_ANSWERS="${ANSWERS}" PCB_EPOCHS=1 PCB_BASE_RUN="${BASE_RUN}" \
            PCB_STOP_AFTER="${stop}" bash "${CODE}/cloud/runpod/pilot_e1_chain.sh" "${run}"
    fi
    [[ -e "runs/${run}/chain/${run}/${step}.ok" ]]
}

# The two mixes, with the script of the separate-jobs plan; the marker stops it from submitting jobs.
do_prepare() {
    mkdir -p runs/r5-base
    [[ -e runs/r5-base/submitted ]] || echo "packed turn (cluster/r5_step.sh): no separate jobs" > runs/r5-base/submitted
    PCB_CODE="${CODE}" PCB_TYPES_WAIT_HOURS=0 bash "${CODE}/cluster/round5_prepare.sbatch" || return 1
    [[ -e runs/r5a/sft/manifest.json && -e runs/r5b/sft/manifest.json ]] || return 1
    date -Is > "${STATE}/prepare.ok"
}

do_tokacts() {
    local run="$1" layers
    # tok-layers-RUN, when there, names that run's layers (fewer layers when the home folder is short).
    local list="${STATE}/tok-layers"
    [[ -s "${STATE}/tok-layers-${run}" ]] && list="${STATE}/tok-layers-${run}"
    read -r -a layers <<< "$(tr -s ' \n\t' ' ' < "${list}")"
    # Round 4's own model is the base model with its adapter: it has no starting model.
    local base="${BASE_RUN}"
    [[ "${run}" == "${SET4}" ]] && base=""
    PCB_CODE="${CODE}" PCB_BASE_RUN="${base}" bash "${CODE}/cluster/tok_acts.sh" "${run}" "${layers[@]}" || return 1
    date -Is > "runs/${run}/chain/${run}/tokacts.ok"
}

do_tokprobe() {
    PCB_CODE="${CODE}" bash "${CODE}/cluster/tok_probe.sh" "$1" || return 1
    date -Is > "runs/$1/chain/$1/tokprobe.ok"
}

do_choose() {
    PCB_CODE="${CODE}" PCB_TYPES_WAIT_HOURS=0 bash "${CODE}/cluster/round5_choose.sbatch" || return 1
    [[ -s runs/r5-base/winner.txt ]]
}

build_plan
left="$(remaining_minutes)"
echo "plan (${left} min left in the job): ${PLAN[*]:-nothing}${ELSEWHERE:+; on other cards:${ELSEWHERE}}"
if [[ -n "${PCB_STEP_PLAN_ONLY:-}" ]]; then exit 0; fi
IDLE="${FAILS}/idle-minutes"
if [[ ${#PLAN[@]} -eq 0 ]]; then
    lock_release
    if [[ -s runs/r5-base/winner.txt ]]; then
        echo "nothing left that can run in this job"
        exit 10
    fi
    # Is the laptop's typing, the collection in another job or another card's step what is awaited?
    # Then wait for it, one line a minute for the watchdog.
    awaited=""
    [[ -n "${ELSEWHERE}" ]] && awaited="steps on other cards"
    if [[ ! -e runs/harvest2.done ]] && job_alive "$(cat runs/harvest2.lock/job 2>/dev/null)"; then
        awaited="the collection in job $(cat runs/harvest2.lock/job)"
    fi
    if [[ -e runs/harvest2.done ]] && ! types_ready harvest2-mixed2-labels; then awaited="the collection's types"; fi
    if [[ -e runs/r5a/chain/r5a/labels.ok && -e runs/r5b/chain/r5b/labels.ok ]] \
        && ! { types_ready r5a-labels && types_ready r5b-labels; }; then
        awaited="the variants' types"
    fi
    echo "waiting for ${awaited:-nothing the laptop sends}: collection done $([[ -e runs/harvest2.done ]] && echo yes || echo no), its types $(types_state harvest2-mixed2-labels), r5a types $(types_state r5a-labels), r5b types $(types_state r5b-labels) ($(date -Is))"
    if [[ -z "${awaited}" ]]; then
        idle=0
        [[ -e "${IDLE}" ]] && idle="$(cat "${IDLE}")"
        if (( idle >= IDLE_LIMIT )); then
            echo "NOTHING CAN RUN and nothing is awaited for ${idle} minutes: the card is given back ($(date -Is))"
            exit 10
        fi
        echo $((idle + 1)) > "${IDLE}" || exit 10
    fi
    sleep "${WAIT_SECONDS}"
    exit 0
fi
rm -f "${IDLE}"
pick="${PLAN[0]}"
for item in "${PLAN[@]}"; do
    if (( ${item##*|} <= left )); then pick="${item}"; break; fi
done
key="${pick%%|*}"
lock_take "$(lock_of "${key}")"
taken=$?
if [[ ${taken} -eq 2 ]]; then
    echo "R5 STEP FAILED: the lock for ${key} cannot be written in ${LOCKS} ($(date -Is))"
    exit 10
elif [[ ${taken} -ne 0 ]]; then
    echo "another job took ${key} first; looking again ($(date -Is))"
    sleep 5
    exit 0
fi
lock_release "$(lock_of "${key}")"
# Another job may have finished this step between the plan and the lock: look again.
if [[ "${key}" == chain:* ]]; then
    IFS=: read -r _ run step <<< "${key}"
    if [[ "$(next_step "${run}")" != "${step}" ]]; then
        echo "${key} was done meanwhile; looking again ($(date -Is))"
        exit 0
    fi
elif [[ "${key}" == prepare && -e "${STATE}/prepare.ok" ]] || [[ "${key}" == choose && -s runs/r5-base/winner.txt ]] \
    || [[ "${key}" == tok*:* && -e "runs/${key#*:}/chain/${key#*:}/${key%%:*}.ok" ]]; then
    echo "${key} was done meanwhile; looking again ($(date -Is))"
    lock_release
    exit 0
fi
echo; echo "===== r5 step ${key} (about ${pick##*|} min; ${left} min left in the job; job ${JOB} on $(hostname); $(date -Is)) ====="
case "${key}" in
    prepare) do_prepare ;;
    choose) do_choose ;;
    chain:*) IFS=: read -r _ run step <<< "${key}"; run_chain "${run}" "${step}" ;;
    tokacts:*) do_tokacts "${key#tokacts:}" ;;
    tokprobe:*) do_tokprobe "${key#tokprobe:}" ;;
    *) echo "unknown step ${key}"; false ;;
esac
status=$?
# prepare and the choice are single steps; a failed step is given back so that another card may try.
case "${key}" in prepare|choose|tok*) lock_release ;; esac
if [[ ${status} -ne 0 ]]; then
    lock_release
    count=0
    [[ -e "${FAILS}/${key}" ]] && count="$(cat "${FAILS}/${key}")"
    # Without the count the step would be tried for ever: end the turn instead.
    echo $((count + 1)) > "${FAILS}/${key}" || { echo "R5 STEP FAILED: ${key}, and the failure could not be recorded"; exit 10; }
    echo "R5 STEP FAILED: ${key} (exit ${status}, failure $((count + 1)) in this job; $(date -Is))"
    exit 1
fi
echo "===== r5 step ${key} done ($(date -Is))"
exit 0
