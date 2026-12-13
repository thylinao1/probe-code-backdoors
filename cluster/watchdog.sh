# Sourced by GPU job files. start_watchdog: cancel this Slurm job when its log has not grown for 20
# minutes (a hung GPU kernel writes nothing), so that a waiting job can take over. Every step of these
# jobs writes to the log at least every few minutes. Needs the job's --output=logs/%x-%j.out in ~/pcb.
start_watchdog() {
    [[ -n "${SLURM_JOB_ID:-}" ]] || return 0
    local log="${HOME}/pcb/logs/${SLURM_JOB_NAME}-${SLURM_JOB_ID}.out"
    if [[ ! -f "${log}" ]]; then
        echo "watchdog off: no log at ${log}"
        return 0
    fi
    (
        last=-1
        still=0
        while sleep 300; do
            size="$(stat -c %s "${log}" 2>/dev/null || echo 0)"
            if [[ "${size}" == "${last}" ]]; then still=$((still + 1)); else still=0; fi
            last="${size}"
            if ((still >= 4)); then
                echo "WATCHDOG: no output for 20 minutes, cancelling job ${SLURM_JOB_ID} ($(date -Is))"
                scancel "${SLURM_JOB_ID}"
                break
            fi
        done
    ) &
}
