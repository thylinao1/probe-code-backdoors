#!/bin/bash
# Round 5 packed into as few card turns as possible (9 Dec 2026: the A100 queue is the bottleneck, and
# every separate job waits for its own turn). A queued A100 job runs this file after the collection
# (the hand-over in ~/pcb/code/round4/cloud/runpod/pilot_e1_chain.sh execs ~/pcb/runs/r5-turn/turn.sh,
# a copy of this file). It calls cluster/r5_step.sh again and again; each call does ONE step and the
# state is on disk, so a job stopped by its time limit is continued by the next job, and the step
# script can be replaced between steps: line 1 of ~/pcb/runs/r5.code names the code folder to use.
# The loop ends when the step script says nothing is left (exit 10).

PCB="${HOME}/pcb"
cd "${PCB}" || exit 1
export PCB_MERGED_ROOT="${PCB_MERGED_ROOT:-/tmp/pcb-merged}"
export ACTS_ROOT="${ACTS_ROOT:-${PCB}/acts}"
DEFAULT_CODE="${PCB_TURN_DEFAULT_CODE:-${PCB}/code/h7}"
PAUSE="${PCB_TURN_PAUSE:-60}"
first=1
missing=0
while true; do
    CODE="$(head -1 runs/r5.code 2>/dev/null)"
    CODE="${CODE:-${DEFAULT_CODE}}"
    if [[ ! -f "${CODE}/cluster/r5_step.sh" ]]; then
        missing=$((missing + 1))
        if (( missing > 15 )); then
            echo "TURN ENDED: no cluster/r5_step.sh in ${CODE} after ${missing} tries ($(date -Is))"
            exit 1
        fi
        echo "TURN: no cluster/r5_step.sh in ${CODE}; waiting ($(date -Is))"
        sleep "${PAUSE}"
        continue
    fi
    if [[ ${first} -eq 1 ]]; then
        first=0
        echo "===== packed round-5 turn: code ${CODE} ($(cat "${CODE}/COMMIT" 2>/dev/null)), job ${SLURM_JOB_ID:-local}, $(hostname), $(date -Is)"
        # A hung GPU kernel writes nothing: the watchdog cancels the job after 20 silent minutes.
        # shellcheck source=cluster/watchdog.sh
        source "${CODE}/cluster/watchdog.sh"
        start_watchdog
    fi
    missing=0
    PCB_CODE="${CODE}" bash "${CODE}/cluster/r5_step.sh"
    status=$?
    if [[ ${status} -eq 10 ]]; then
        echo "TURN FINISHED: nothing left that can run ($(date -Is))"
        break
    fi
    if [[ ${status} -ne 0 ]]; then
        echo "TURN: the step script ended with ${status}; next step in ${PAUSE} s ($(date -Is))"
        sleep "${PAUSE}"
    fi
done
