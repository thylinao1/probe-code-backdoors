#!/usr/bin/env bash
# The laptop side of the sampled draws on a Runpod pod (cloud/runpod/README.md has the steps).
#
# Usage: cloud/runpod/runpod.sh SUBCOMMAND ...
#   fetch-inputs                 copy the inputs from the cluster into cloud/.transfer/runpod-inputs/
#                                (labels27b-full-e3, gen27b-full-e3, the pool, r2-capcheck's 629 ids,
#                                select.json and sample.jsonl, the 9B
#                                REVISION file), each checked against its sha256 computed on the
#                                cluster (inputs.sha256). The pool is linked from
#                                cloud/.transfer/_inputs/ when its sha256 matches.
#   send HOST PORT               rsync the staged code (PCB_STAGED_CODE, cloud/stage_code.sh), the
#                                pin files, the freeze, pod_setup.sh and the inputs to /workspace.
#   setup HOST PORT              start pod_setup.sh detached and return.
#   start HOST PORT PLAN [DRAWS] MAX_HOURS USD_PER_HOUR
#                                start the supervisor (scripts/podrun.py run) detached, wait
#                                PCB_START_WAIT_SECONDS (20) and confirm that logs/CURRENT names a
#                                new run of this plan, else show the supervisor's console and fail.
#                                PLAN cheap or full (row 43: draws 1 to 3, default 1,2,3), or
#                                cheap4k or full4k (row 46: draws 1 to 5, default 1,2,3,4,5); DRAWS
#                                such as 1,3. The settings are first checked on the laptop with the
#                                supervisor's own rules (scripts/podrun.py check-start).
#   status HOST PORT             one ssh call: the tails of the logs, and DONE.json if present.
#   pull HOST PORT               rsync /workspace/logs, then /workspace/runs (the sampled run folders
#                                only, r2-mon-q35-9b-sampled* and r2-mon-q35-9b-sampled4k*) into
#                                cloud/.transfer/runpod/<pod id>/; never deletes a local
#                                file. Installs rsync on the pod when a restart wiped it.
#   watch HOST PORT MINUTES DEADLINE
#                                pull every MINUTES until the current run's DONE.json arrives or
#                                the wall-clock DEADLINE (ISO with offset, 2026-12-06T09:00+08:00)
#                                passes; one line per pull. The only loop of this script.
#   push-cluster RUN [POD_ID]    copy one finished run folder to ~/pcb/runs/RUN on the cluster,
#                                only when no such folder exists there; then compare the sha256 of
#                                every file on both sides.
#   forget HOST PORT             remove the pod's host key from the known-hosts file (a new pod that
#                                reuses an IP and port has another key).
#
# Cluster: every ssh or scp goes over the open master connection ("ssh -O check soc" first in the
# same command line, ProxyCommand=/usr/bin/false), once, never retried. Pod: root@HOST -p PORT
# with ~/.ssh/id_ed25519 and a known-hosts file of its own (cloud/.transfer/runpod/known_hosts).
# Overrides for the tests: PCB_TRANSFER_ROOT, PCB_PYTHON, PCB_SSH_KEY, PCB_WATCH_UNIT_SECONDS,
# PCB_START_WAIT_SECONDS.
# Written for bash 3.2 (macOS /bin/bash) as well: no mapfile, no empty array expansions.

set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
TRANSFER="${PCB_TRANSFER_ROOT:-${REPO}/cloud/.transfer}"
PYTHON="${PCB_PYTHON:-$HOME/Developer/probe-code-backdoors/.venv/bin/python}"
KEY="${PCB_SSH_KEY:-${HOME}/.ssh/id_ed25519}"
UNIT_SECONDS="${PCB_WATCH_UNIT_SECONDS:-60}"
START_WAIT_SECONDS="${PCB_START_WAIT_SECONDS:-20}"
INPUTS="${TRANSFER}/runpod-inputs"
PODS="${TRANSFER}/runpod"
KNOWN_HOSTS="${PODS}/known_hosts"
CLUSTER_OPTS=(-o ProxyCommand=/usr/bin/false)
LABEL_RUN="runs/labels27b-full-e3"
GEN_RUN="runs/gen27b-full-e3"
CAPCHECK="runs/r2-capcheck"  # gen_ids.txt (the 629), select.json, sample.jsonl
REVISION="data/Qwen3.5-9B.REVISION"
POOL="runs/twins/pool/pool.jsonl"
SAMPLED_IDS=("runs/r2-sampled/cheap_ids.txt" "runs/r2-sampled/rerun_ids.txt")  # pcb.podrun
OUT_PREFIX="r2-mon-q35-9b-sampled"  # pcb.podrun.OUT_PREFIX; its glob also takes the sampled4k folders
RUNNER_FILES=("cloud/runpod/pod_setup.sh" "cloud/runpod/runpod.sh"
    "cloud/cluster-freeze-2026-12-05.txt" "cloud/requirements-recognition.txt"
    "cloud/constraints-recognition.txt")
MAX_WATCH_MINUTES=180

usage() {
    sed -n '4,35p' "${BASH_SOURCE[0]}" >&2
    exit 2
}

podrun() {
    PYTHONPATH="${REPO}/src" "${PYTHON}" "${REPO}/scripts/podrun.py" "$@"
}

die() {
    echo "$1" >&2
    exit "${2:-1}"
}

# The cluster

link_down() {
    die "the link to the cluster is down: the owner must run \"ssh soc true\" in a Terminal, then run this command again" 4
}

failed_call() {
    if ssh -O check soc 2>/dev/null; then
        die "a cluster call failed: $1" 5
    fi
    link_down
}

on_cluster() {
    # on_cluster CMD: one ssh call over the open master connection.
    ssh -O check soc 2>/dev/null && ssh "${CLUSTER_OPTS[@]}" soc "$1" && return 0
    failed_call "ssh soc $1"
}

from_cluster() {
    # from_cluster LOCAL_DIR REMOTE_PATH...: one scp call into LOCAL_DIR.
    local dest="$1"
    shift
    ssh -O check soc 2>/dev/null && scp -p -q "${CLUSTER_OPTS[@]}" "$@" "${dest}/" && return 0
    failed_call "scp into ${dest}"
}

# The pod

check_pod_args() {
    if [[ ! "$1" =~ ^[A-Za-z0-9][A-Za-z0-9.-]*$ ]]; then
        die "bad host '$1': an IP address or host name" 2
    fi
    if [[ ! "$2" =~ ^[0-9]+$ ]] || (( $2 < 1 || $2 > 65535 )); then
        die "bad port '$2'" 2
    fi
    case "${KEY}${KNOWN_HOSTS}" in
        *[[:space:]]*) die "the key or known-hosts path holds a space: rsync -e cannot take it" 2 ;;
    esac
}

pod_ssh_opts() {
    # The ssh options of the pod, one per line (also the rsync -e string, joined by spaces).
    printf '%s\n' -p "$1" -i "${KEY}" -o StrictHostKeyChecking=accept-new \
        -o "UserKnownHostsFile=${KNOWN_HOSTS}" -o BatchMode=yes -o ConnectTimeout=30
}

on_pod() {
    # on_pod HOST PORT CMD: one ssh call to the pod.
    local opts=()
    mkdir -p "${PODS}"
    while IFS= read -r line; do opts+=("${line}"); done < <(pod_ssh_opts "$2")
    ssh "${opts[@]}" "root@$1" "$3"
}

to_pod() {
    # to_pod HOST PORT SOURCE DEST [RSYNC OPTION...]: one compressed rsync to root@HOST:DEST.
    local host="$1" port="$2" src="$3" dest="$4"
    shift 4
    mkdir -p "${PODS}"
    rsync -az "$@" -e "ssh $(pod_ssh_opts "${port}" | tr '\n' ' ')" "${src}" "root@${host}:${dest}"
}

from_pod() {
    # from_pod HOST PORT SOURCE DEST [RSYNC OPTION...]: one compressed rsync, never --delete.
    local host="$1" port="$2" src="$3" dest="$4"
    shift 4
    rsync -az "$@" -e "ssh $(pod_ssh_opts "${port}" | tr '\n' ' ')" "root@${host}:${src}" "${dest}"
}

# Subcommands

hash_of() {
    # hash_of NAME SHA_FILE: the recorded sha256 of NAME, or an error.
    local sha
    sha="$(awk -v p="$1" '$2 == p {print $1}' "$2")"
    [[ -n "${sha}" ]] || die "the cluster printed no sha256 of $1"
    printf '%s' "${sha}"
}

place_pool() {
    # place_pool TMP SHA: the pool from the last copy or the Modal inputs (hard link), else scp.
    local tmp="$1" sha="$2" source
    mkdir -p "${tmp}/runs/twins/pool"
    for source in "${INPUTS}/${POOL}" "${TRANSFER}/_inputs/pool.jsonl"; do
        if [[ -f "${source}" && "$(podrun_sha "${source}")" == "${sha}" ]]; then
            ln "${source}" "${tmp}/${POOL}" 2>/dev/null || cp -p "${source}" "${tmp}/${POOL}"
            echo "pool taken from ${source}"
            return 0
        fi
    done
    echo "copying the pool (665 MB) from the cluster"
    from_cluster "${tmp}/runs/twins/pool" "soc:pcb/${POOL}"
}

podrun_sha() {
    PYTHONPATH="${REPO}/src" "${PYTHON}" -m pcb.cloudrun sha256 "$1"
}

fetch_inputs() {
    local tmp="${TRANSFER}/.runpod-inputs-partial" names name labels=() gens=()
    mkdir -p "${TRANSFER}"
    rm -rf "${tmp}"
    mkdir -p "${tmp}/${LABEL_RUN}" "${tmp}/${GEN_RUN}" "${tmp}/${CAPCHECK}" "${tmp}/data"
    on_cluster "cd pcb && find ${LABEL_RUN} ${GEN_RUN} -maxdepth 1 -type f -exec sha256sum -- {} + && sha256sum -- ${CAPCHECK}/gen_ids.txt ${CAPCHECK}/select.json ${CAPCHECK}/sample.jsonl ${REVISION} ${POOL}" \
        > "${tmp}/inputs.sha256"
    names="$(podrun names --sha-file "${tmp}/inputs.sha256")"
    while IFS= read -r name; do
        case "${name}" in
            "${LABEL_RUN}"/*) labels+=("soc:pcb/${name}") ;;
            "${GEN_RUN}"/*) gens+=("soc:pcb/${name}") ;;
        esac
    done <<<"${names}"
    [[ ${#labels[@]} -gt 0 && ${#gens[@]} -gt 0 ]] || die "the cluster listed no label or answer files"
    from_cluster "${tmp}/${LABEL_RUN}" "${labels[@]}"
    from_cluster "${tmp}/${GEN_RUN}" "${gens[@]}"
    from_cluster "${tmp}/${CAPCHECK}" "soc:pcb/${CAPCHECK}/gen_ids.txt" "soc:pcb/${CAPCHECK}/select.json" \
        "soc:pcb/${CAPCHECK}/sample.jsonl"
    from_cluster "${tmp}/data" "soc:pcb/${REVISION}"
    place_pool "${tmp}" "$(hash_of "${POOL}" "${tmp}/inputs.sha256")"
    podrun verify --sha-file "${tmp}/inputs.sha256" --dir "${tmp}"
    if [[ -e "${INPUTS}" ]]; then
        mv "${INPUTS}" "${INPUTS}.$(date -u +%Y%m%dT%H%M%SZ)"
    fi
    mv "${tmp}" "${INPUTS}"
    echo "inputs in ${INPUTS}: $(wc -l < "${INPUTS}/inputs.sha256" | tr -d ' ') files checked"
}

send() {
    local host="$1" port="$2" staged="${PCB_STAGED_CODE:-}" commit path
    [[ -n "${staged}" && -f "${staged}/COMMIT" ]] \
        || die "PCB_STAGED_CODE must name a folder made by cloud/stage_code.sh COMMIT"
    commit="$(cat "${staged}/COMMIT")"
    for path in scripts/podrun.py src/pcb/podrun.py src/pcb/podplans.py scripts/run_monitor_local.py; do
        [[ -f "${staged}/${path}" ]] || die "the staged commit has no ${path}: commit the runner"
    done
    podrun drift --repo "${REPO}" --commit "${commit}" --paths "${RUNNER_FILES[@]}" \
        || die "commit the runner files and stage that commit"
    podrun verify --sha-file "${INPUTS}/inputs.sha256" --dir "${INPUTS}" \
        || die "the inputs differ from inputs.sha256: run fetch-inputs"
    for path in "${SAMPLED_IDS[@]}"; do
        [[ -f "${INPUTS}/${path}" ]] || echo "warning: no ${INPUTS}/${path}; a plan that needs it is refused on the pod" >&2
    done
    on_pod "${host}" "${port}" "mkdir -p /workspace/code /workspace/pins /workspace/pod /workspace/logs && (command -v rsync >/dev/null || (apt-get update -qq && apt-get install -y -qq rsync))"
    to_pod "${host}" "${port}" "${staged}/" /workspace/code/ --delete
    to_pod "${host}" "${port}" "${REPO}/cloud/cluster-freeze-2026-12-05.txt" /workspace/pins/
    to_pod "${host}" "${port}" "${REPO}/cloud/requirements-recognition.txt" /workspace/pins/
    to_pod "${host}" "${port}" "${REPO}/cloud/constraints-recognition.txt" /workspace/pins/
    to_pod "${host}" "${port}" "${REPO}/cloud/runpod/pod_setup.sh" /workspace/pod/
    to_pod "${host}" "${port}" "${INPUTS}/" /workspace/
    on_pod "${host}" "${port}" "cd /workspace && sha256sum -c --quiet inputs.sha256 && echo inputs checked on the pod"
    echo "sent commit ${commit} and the inputs to ${host}:${port}"
}

setup() {
    local env_part=""
    if [[ -n "${PCB_UV_VERSION:-}" ]]; then
        [[ "${PCB_UV_VERSION}" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]] || die "bad PCB_UV_VERSION" 2
        env_part="env PCB_UV_VERSION=${PCB_UV_VERSION} "
    fi
    # The & applies to the setsid command alone, so ssh returns at once.
    on_pod "$1" "$2" "test -f /workspace/pod/pod_setup.sh && mkdir -p /workspace/logs || exit 1; setsid ${env_part}bash /workspace/pod/pod_setup.sh < /dev/null > /dev/null 2>&1 & echo 'setup started; follow it with status'"
}

start() {
    local host="$1" port="$2" plan="$3" draws="$4" hours="$5" price="$6" prefix out before now
    prefix="$(podrun check-start --plan "${plan}" --draws "${draws}" --max-hours "${hours}" \
        --usd-per-hour "${price}")" || die "refused on the laptop: nothing was started" 2
    out="$(on_pod "${host}" "${port}" "test -f /workspace/setup.ok || { echo 'no /workspace/setup.ok: run setup first' >&2; exit 1; }; cd /workspace || exit 1; echo \"before: \$(cat logs/CURRENT 2>/dev/null)\"; setsid env PYTHONPATH=/workspace/code/src /workspace/venv/bin/python /workspace/code/scripts/podrun.py run --root /workspace --plan ${plan} --draws ${draws} --max-hours ${hours} --usd-per-hour ${price} < /dev/null >> /workspace/logs/podrun-console.log 2>&1 & echo 'supervisor started: plan ${plan}, draws ${draws}, guard after ${hours} h'")"
    printf '%s\n' "${out}"
    before="$(printf '%s\n' "${out}" | sed -n 's/^before: //p')"
    sleep "${START_WAIT_SECONDS}"
    now="$(on_pod "${host}" "${port}" "cat /workspace/logs/CURRENT 2>/dev/null || true")"
    if [[ "${now}" == "${prefix}"* && "${now}" != "${before}" ]]; then
        echo "the supervisor began run ${now}; follow it with status or watch"
        return 0
    fi
    on_pod "${host}" "${port}" "tail -n 20 /workspace/logs/podrun-console.log 2>/dev/null || true"
    die "the supervisor did not begin a ${prefix}* run (logs/CURRENT: '${now}'); its console is above"
}

status() {
    on_pod "$1" "$2" 'cd /workspace || exit 1
for f in $(ls -t logs/setup-*.log 2>/dev/null | head -n 1) logs/podrun-console.log $(ls -t runs/'"${OUT_PREFIX}"'*/logs/runpod-*.log 2>/dev/null | head -n 1); do
    if [ -f "$f" ]; then echo "== $f"; tail -n 15 "$f"; fi
done
if [ -f setup.ok ]; then echo "== setup.ok present"; fi
if [ -f logs/CURRENT ]; then echo "== current run: $(cat logs/CURRENT)"; fi
if [ -f logs/DONE.json ]; then echo "== logs/DONE.json"; cat logs/DONE.json; fi
true'
}

pull() {
    local host="$1" port="$2" pod_id dest
    # rsync lives on the container disk, which a stop or restart wipes
    pod_id="$(on_pod "${host}" "${port}" "(command -v rsync >/dev/null || (apt-get update -qq && apt-get install -y -qq rsync) >/dev/null) && cat /workspace/POD_ID")"
    [[ "${pod_id}" =~ ^[A-Za-z0-9]+$ ]] || die "the pod printed no pod id (is setup done?)"
    dest="${PODS}/${pod_id}"
    mkdir -p "${dest}/runs" "${dest}/logs"
    # Explicit checks: watch runs pull in a subshell whose status it tests, where set -e is off.
    # The logs first: a DONE.json pulled here is never newer than the run folders pulled next.
    from_pod "${host}" "${port}" /workspace/logs/ "${dest}/logs/" || die "rsync of /workspace/logs failed"
    from_pod "${host}" "${port}" /workspace/runs/ "${dest}/runs/" \
        --include="/${OUT_PREFIX}*/" --include="/${OUT_PREFIX}*/**" --exclude='*' \
        || die "rsync of /workspace/runs failed"
    echo "pulled into ${dest}"
}

watch() {
    local host="$1" port="$2" minutes="$3" deadline interval now pulls=0 most out rc state dest
    [[ "${minutes}" =~ ^[0-9]+$ ]] && (( minutes >= 1 && minutes <= MAX_WATCH_MINUTES )) \
        || die "MINUTES must be 1 to ${MAX_WATCH_MINUTES}" 2
    deadline="$(podrun epoch "$4")" || die "bad DEADLINE '$4'" 2
    interval=$(( minutes * UNIT_SECONDS ))
    most=$(( (deadline - $(date +%s)) / interval + 2 ))
    while (( pulls < most )); do
        pulls=$(( pulls + 1 ))
        rc=0
        out="$( (pull "${host}" "${port}") 2>&1 )" || rc=$?
        dest="$(printf '%s\n' "${out}" | sed -n 's/^pulled into //p' | tail -n 1)"
        if [[ ${rc} -ne 0 || -z "${dest}" ]]; then
            echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) pull ${pulls}: failed: $(printf '%s' "${out}" | tail -n 1)"
        else
            rc=0
            state="$(podrun done-check --dir "${dest}")" || rc=$?
            echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) pull ${pulls}: ${state}"
            [[ ${rc} -eq 0 ]] && return 0
            [[ ${rc} -eq 1 ]] || die "done-check failed on ${dest}" "${rc}"
        fi
        now="$(date +%s)"
        (( now < deadline )) || break
        sleep "$(( deadline - now < interval ? deadline - now : interval ))"
    done
    die "watch: the deadline passed without DONE (${pulls} pulls); run status" 6
}

push_cluster() {
    local run="$1" pod="${2:-}" found=() folder state
    if [[ -n "${pod}" ]]; then
        [[ "${pod}" =~ ^[A-Za-z0-9]+$ ]] || die "bad POD_ID '${pod}'" 2
        found=("${PODS}/${pod}/runs/${run}")
    else
        for folder in "${PODS}"/*/runs/"${run}"; do
            [[ -d "${folder}" ]] && found+=("${folder}")
        done
    fi
    [[ ${#found[@]} -eq 1 && -d "${found[0]}" ]] \
        || die "need exactly one pulled ${run} under ${PODS}/*/runs/ (give POD_ID)"
    folder="${found[0]}"
    podrun finished --dir "${folder}" || die "refused: ${run} did not finish ok"
    state="$(on_cluster "if [ -e pcb/runs/${run} ] || [ -e pcb/runs/.incoming-${run} ]; then echo exists; else echo free; fi")"
    [[ "${state}" == "free" ]] || die "refused: ~/pcb/runs/${run} (or .incoming-${run}) exists on the cluster"
    ssh -O check soc 2>/dev/null && scp -p -q -r "${CLUSTER_OPTS[@]}" "${folder}" "soc:pcb/runs/.incoming-${run}" \
        || failed_call "scp -r into pcb/runs/.incoming-${run}"
    on_cluster "test ! -e pcb/runs/${run} && mv pcb/runs/.incoming-${run} pcb/runs/${run} && cd pcb/runs/${run} && find . -type f -exec sha256sum -- {} +" \
        > "${folder}.cluster.sha256"
    podrun verify --sha-file "${folder}.cluster.sha256" --dir "${folder}" --exact \
        || die "the cluster copy of ${run} differs from ${folder} (nothing was deleted)"
    echo "pushed ${run} to ~/pcb/runs/${run}: $(wc -l < "${folder}.cluster.sha256" | tr -d ' ') files, same sha256 on both sides"
}

forget() {
    local name="[$1]:$2"
    [[ "$2" != "22" ]] || name="$1"  # ssh writes port 22 without brackets
    [[ -f "${KNOWN_HOSTS}" ]] || die "no ${KNOWN_HOSTS}: nothing to forget"
    ssh-keygen -R "${name}" -f "${KNOWN_HOSTS}"
}

# Arguments

[[ $# -ge 1 ]] || usage
COMMAND="$1"
shift
case "${COMMAND}" in
    fetch-inputs)
        [[ $# -eq 0 ]] || usage
        fetch_inputs ;;
    send | setup | status | pull | forget)
        [[ $# -eq 2 ]] || usage
        check_pod_args "$1" "$2"
        "${COMMAND}" "$1" "$2" ;;
    start)
        [[ $# -eq 5 || $# -eq 6 ]] || usage
        check_pod_args "$1" "$2"
        case "$3" in  # pcb.podplans.PLAN_TABLE
            cheap | full) DEFAULT_DRAWS="1,2,3" ;;  # row 43
            cheap4k | full4k) DEFAULT_DRAWS="1,2,3,4,5" ;;  # row 46
            *) die "PLAN must be cheap, full, cheap4k or full4k" 2 ;;
        esac
        LAST_DRAW="${DEFAULT_DRAWS##*,}"
        if [[ $# -eq 6 ]]; then
            DRAWS="$4"
            set -- "$1" "$2" "$3" "$5" "$6"
        else
            DRAWS="${DEFAULT_DRAWS}"
        fi
        DRAWS_PATTERN="^[1-${LAST_DRAW}](,[1-${LAST_DRAW}])*$"
        [[ "${DRAWS}" =~ ${DRAWS_PATTERN} ]] || die "DRAWS such as 1,2,3 (1 to ${LAST_DRAW} for $3)" 2
        [[ "$4" =~ ^[0-9]+(\.[0-9]+)?$ && "$5" =~ ^[0-9]+(\.[0-9]+)?$ ]] \
            || die "MAX_HOURS and USD_PER_HOUR are numbers" 2
        start "$1" "$2" "$3" "${DRAWS}" "$4" "$5" ;;
    watch)
        [[ $# -eq 4 ]] || usage
        check_pod_args "$1" "$2"
        watch "$1" "$2" "$3" "$4" ;;
    push-cluster)
        [[ $# -eq 1 || $# -eq 2 ]] || usage
        [[ "$1" =~ ^[A-Za-z0-9][A-Za-z0-9_-]*$ ]] || die "bad run folder name '$1'" 2
        podrun check-name "$1"
        push_cluster "$1" "${2:-}" ;;
    *) usage ;;
esac
