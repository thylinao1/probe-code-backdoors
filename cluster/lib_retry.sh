# Sourced by the API job files (twins.sbatch, types.sbatch).
#
# The API scripts save finished items and stop with a non-zero exit code when
# the provider fails five times in a row (twelve times, about 25 minutes, for
# rate-limit replies). run_until_done waits and starts the
# same command again, so a provider outage does not end the job.
#
# It gives up when the command stops within FAST_S seconds while the API
# answers the live probe, FAST_LIMIT times in a row: that is a defect in the
# run (for example a changed prompt), not an outage.
#
# Needs: PYTHON, RPM and PROBE_ALIASES (a bash array) set by the caller.

MAX_TRIES="${MAX_TRIES:-40}"
WAIT_S="${WAIT_S:-600}"
FAST_S=120
FAST_LIMIT=3

run_until_done() {
    local try status started fast=0
    for ((try = 1; try <= MAX_TRIES; try++)); do
        started=${SECONDS}
        status=0
        "$@" || status=$?
        if [[ ${status} -eq 0 ]]; then
            return 0
        fi
        echo "try ${try} of ${MAX_TRIES}: exit code ${status} after $((SECONDS - started)) s, $(date -Is)"
        if ((SECONDS - started < FAST_S)) \
            && "${PYTHON}" -m pcb.llm.probe --aliases "${PROBE_ALIASES[@]}" --rpm "${RPM}"; then
            fast=$((fast + 1))
            if ((fast >= FAST_LIMIT)); then
                echo "the API answers and the run stops at once, ${fast} times in a row: not an outage" >&2
                return "${status}"
            fi
        else
            fast=0
        fi
        sleep "${WAIT_S}"
    done
    echo "gave up after ${MAX_TRIES} tries" >&2
    return 1
}
