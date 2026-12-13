#!/usr/bin/env bash
# Move the recognition check's small files between the cluster, the laptop and the Modal
# volume pcb-runs. Every copy passes through cloud/.transfer/ on the laptop; the model
# weights never do (download_weights in cloud/modal_recognition.py fetches them on Modal).
#
# Usage: cloud/recog_transfer.sh pull|upload|get|push RDIR   (or: push RDIR --partial)
#   pull RDIR    copy ~/pcb/runs/RDIR (its top-level files and logs/), the pool (only when the
#                laptop copy is missing or differs) and the REVISION file in ~/pcb/data of every
#                model the runner may run (REVISION_FILES) from the
#                cluster to cloud/.transfer/, record the cluster's sha256 of every pulled file
#                in cloud/.transfer/RDIR.pull.sha256, check the copies against it, then upload.
#   upload RDIR  put the pulled folder into the volume at /RDIR (refused by Modal when /RDIR
#                already holds those files) and the inputs (pool, every REVISION file) at /_inputs.
#   get RDIR     copy /RDIR from the volume to cloud/.transfer/RDIR-back/ (an older -back
#                folder is renamed with a UTC time stamp, never deleted).
#   push RDIR    copy the returned files to ~/pcb/runs/RDIR, only when every cluster file is
#                unchanged since the pull, every append-only file still starts with the pulled
#                bytes, every pulled record of detect_scores.jsonl and ask_replies.jsonl is still
#                there, no run lock is in the returned folder and the last line of
#                cloud_runs.jsonl says ok (python -m pcb.cloudrun push-plan; --partial skips the
#                last two). The files go to pcb/runs/RDIR/.incoming/ first; one ssh call then
#                checks their hashes and moves them into place, so a dropped link never leaves
#                a cluster file half written. Never deletes a cluster file. Afterwards the pull
#                record becomes the cluster's new state (the old one is kept, time stamped).
#
# Cluster rules: every ssh or scp goes over the already open master connection (ssh -O check
# first, ProxyCommand=/usr/bin/false so that no new connection is made), once, never retried.
# Overrides for the tests: PCB_TRANSFER_ROOT, PCB_PYTHON, PCB_MODAL.
# Written for bash 3.2 (macOS /bin/bash) as well: no mapfile, no empty array expansions.

set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TRANSFER="${PCB_TRANSFER_ROOT:-${REPO}/cloud/.transfer}"
PYTHON="${PCB_PYTHON:-$HOME/Developer/probe-code-backdoors/.venv/bin/python}"
MODAL="${PCB_MODAL:-$HOME/Developer/cloud-tools/.venv/bin/modal}"
VOLUME="pcb-runs"
POOL_REMOTE="pcb/runs/twins/pool/pool.jsonl"
# The pinned revision file of every model in pcb.cloudrun.RUNNER_MODELS (a test keeps them equal).
REVISION_FILES=("Qwen3.8-27B.REVISION" "Qwen3.5-9B.REVISION")
DATA_REMOTE="pcb/data"
INPUTS="${TRANSFER}/_inputs"
SSH_OPTS=(-o ProxyCommand=/usr/bin/false)
INCOMING=".incoming"  # pcb.cloudrun.INCOMING_DIR

usage() {
    echo "usage: cloud/recog_transfer.sh pull|upload|get|push RDIR (push RDIR --partial)" >&2
    exit 2
}

cloudrun() {
    PYTHONPATH="${REPO}/src" "${PYTHON}" -m pcb.cloudrun "$@"
}

link_down() {
    echo "the link to the cluster is down: the owner must run \"ssh soc true\" in a Terminal," \
        "then run this command again" >&2
    exit 4
}

failed_call() {
    # After a failed ssh or scp: was it the link or the command?
    if ssh -O check soc 2>/dev/null; then
        echo "a cluster call failed: $1" >&2
        exit 5
    fi
    link_down
}

on_cluster() {
    # on_cluster CMD: one ssh call over the open master connection.
    ssh -O check soc 2>/dev/null && ssh "${SSH_OPTS[@]}" soc "$1" && return 0
    failed_call "ssh soc $1"
}

from_cluster() {
    # from_cluster LOCAL_DIR REMOTE_PATH...: one scp call into LOCAL_DIR.
    local dest="$1"
    shift
    ssh -O check soc 2>/dev/null && scp -p -q "${SSH_OPTS[@]}" "$@" "${dest}/" && return 0
    failed_call "scp into ${dest}"
}

to_cluster() {
    # to_cluster REMOTE_DIR LOCAL_FILE...: one scp call into soc:REMOTE_DIR.
    local remote="$1"
    shift
    ssh -O check soc 2>/dev/null && scp -p -q "${SSH_OPTS[@]}" "$@" "soc:${remote}/" && return 0
    failed_call "scp to soc:${remote}"
}

list_cmd() {
    # The remote command printing sha256sum lines of the run folder's files and logs/.
    printf '%s' "cd pcb/runs/$1 && find . -maxdepth 1 -type f -exec sha256sum -- {} + &&" \
        " if [ -d logs ]; then find logs -maxdepth 1 -type f -exec sha256sum -- {} +; fi"
}

fetch_names() {
    # fetch_names LOCAL_DIR REMOTE_DIR NAME...: one scp call for soc:REMOTE_DIR/NAME of each name.
    local dest="$1" remote="$2" name sources=()
    shift 2
    for name in "$@"; do
        sources+=("soc:${remote}/${name}")
    done
    from_cluster "${dest}" "${sources[@]}"
}

pull_inputs() {
    # pull_inputs RECORD: fetch every REVISION file and, when needed, the pool; add their hashes.
    # One ssh call hashes them all and one scp call fetches the REVISION files.
    local record="$1" raw pool_sha rev_sha name remote paths="" sources=() lines=""
    for name in "${REVISION_FILES[@]}"; do
        paths="${paths} ${DATA_REMOTE}/${name}"
        sources+=("soc:${DATA_REMOTE}/${name}")
    done
    raw="$(on_cluster "sha256sum -- ${POOL_REMOTE}${paths}")"
    pool_sha="$(awk -v p="${POOL_REMOTE}" '$2 == p {print $1}' <<<"${raw}")"
    if [[ -z "${pool_sha}" ]]; then
        echo "could not read the hash of the pool" >&2
        exit 1
    fi
    for name in "${REVISION_FILES[@]}"; do
        remote="${DATA_REMOTE}/${name}"
        rev_sha="$(awk -v p="${remote}" '$2 == p {print $1}' <<<"${raw}")"
        if [[ -z "${rev_sha}" ]]; then
            echo "could not read the hash of ${remote}" >&2
            exit 1
        fi
        lines="${lines}${rev_sha}  _inputs/${name}"$'\n'
    done
    mkdir -p "${INPUTS}"
    from_cluster "${INPUTS}" "${sources[@]}"
    if [[ ! -f "${INPUTS}/pool.jsonl" || "$(cloudrun sha256 "${INPUTS}/pool.jsonl")" != "${pool_sha}" ]]; then
        echo "copying the pool (665 MB) from the cluster"
        from_cluster "${INPUTS}" "soc:${POOL_REMOTE}"
    fi
    printf '%s  _inputs/pool.jsonl\n%s' "${pool_sha}" "${lines}" >> "${record}"
}

pull() {
    local rdir="$1" dest="${TRANSFER}/$1" tmp="${TRANSFER}/.pull-$1"
    local record="${TRANSFER}/$1.pull.sha256" names top=() logs=() name
    if [[ -e "${dest}" || -e "${record}" ]]; then
        echo "${dest} or its pull record exists: this folder was pulled already" >&2
        exit 1
    fi
    mkdir -p "${TRANSFER}"
    rm -rf "${tmp}"
    mkdir -p "${tmp}/logs"
    on_cluster "$(list_cmd "${rdir}")" > "${tmp}.sha256"
    names="$(cloudrun names --sha-file "${tmp}.sha256")"
    while IFS= read -r name; do
        [[ -z "${name}" ]] && continue
        if [[ "${name}" == logs/* ]]; then logs+=("${name#logs/}"); else top+=("${name}"); fi
    done <<<"${names}"
    if [[ ${#top[@]} -eq 0 ]]; then
        echo "~/pcb/runs/${rdir} holds no files" >&2
        exit 1
    fi
    fetch_names "${tmp}" "pcb/runs/${rdir}" "${top[@]}"
    if [[ ${#logs[@]} -gt 0 ]]; then
        fetch_names "${tmp}/logs" "pcb/runs/${rdir}/logs" "${logs[@]}"
    else
        rmdir "${tmp}/logs"
    fi
    pull_inputs "${tmp}.sha256"
    cloudrun verify --sha-file "${tmp}.sha256" --dir "${tmp}" --inputs-dir "${INPUTS}"
    mv "${tmp}.sha256" "${record}"
    mv "${tmp}" "${dest}"
    echo "pulled ${rdir}: $(wc -l < "${record}" | tr -d ' ') files checked against ${record}"
    upload "${rdir}"
}

upload() {
    local rdir="$1" dest="${TRANSFER}/$1" marker="${INPUTS}/pool.uploaded.sha256" pool_sha name
    if [[ ! -d "${dest}" || ! -f "${INPUTS}/pool.jsonl" ]]; then
        echo "nothing pulled for ${rdir}: run pull first" >&2
        exit 1
    fi
    for name in "${REVISION_FILES[@]}"; do
        if [[ ! -f "${INPUTS}/${name}" ]]; then
            echo "missing ${INPUTS}/${name}: run pull first" >&2
            exit 1
        fi
    done
    "${MODAL}" volume put "${VOLUME}" "${dest}" "/${rdir}"
    for name in "${REVISION_FILES[@]}"; do
        "${MODAL}" volume put --force "${VOLUME}" "${INPUTS}/${name}" "/_inputs/${name}"
    done
    pool_sha="$(cloudrun sha256 "${INPUTS}/pool.jsonl")"
    if [[ "$(cat "${marker}" 2>/dev/null)" != "${pool_sha}" ]]; then
        "${MODAL}" volume put --force "${VOLUME}" "${INPUTS}/pool.jsonl" "/_inputs/pool.jsonl"
        printf '%s\n' "${pool_sha}" > "${marker}"
    fi
    echo "uploaded ${rdir} and the inputs to the volume ${VOLUME}"
}

get() {
    local rdir="$1" back="${TRANSFER}/$1-back" tmp="${TRANSFER}/.get-$1"
    mkdir -p "${TRANSFER}"
    if [[ -e "${back}" ]]; then
        mv "${back}" "${back}.$(date -u +%Y%m%dT%H%M%SZ)"
    fi
    rm -rf "${tmp}"
    mkdir "${tmp}"
    "${MODAL}" volume get "${VOLUME}" "/${rdir}" "${tmp}"
    mv "${tmp}/${rdir}" "${back}"
    rmdir "${tmp}"
    echo "returned files in ${back}:"
    (cd "${back}" && find . -type f | sort)
    if [[ -f "${back}/cloud_runs.jsonl" ]]; then
        echo "last cloud run:"
        tail -n 1 "${back}/cloud_runs.jsonl"
    fi
}

copy_into_incoming() {
    # copy_into_incoming RDIR BACK NAMES_FILE: scp the files into pcb/runs/RDIR/.incoming/.
    local rdir="$1" back="$2" names="$3" name top=() logs=()
    while IFS= read -r name; do
        [[ -z "${name}" ]] && continue
        if [[ "${name}" == logs/* ]]; then logs+=("${back}/${name}"); else top+=("${back}/${name}"); fi
    done < "${names}"
    on_cluster "mkdir -p pcb/runs/${rdir}/${INCOMING}/logs"
    if [[ ${#top[@]} -gt 0 ]]; then
        to_cluster "pcb/runs/${rdir}/${INCOMING}" "${top[@]}"
    fi
    if [[ ${#logs[@]} -gt 0 ]]; then
        to_cluster "pcb/runs/${rdir}/${INCOMING}/logs" "${logs[@]}"
    fi
}

rebase() {
    # rebase RDIR AFTER: after a checked push the pull record is the cluster's new state, so a
    # later run of the same folder can be pushed too. The old record and folder are kept.
    local rdir="$1" after="$2" stamp new="${TRANSFER}/.rebase-$1"
    local pulled="${TRANSFER}/$1" record="${TRANSFER}/$1.pull.sha256"
    stamp="$(date -u +%Y%m%dT%H%M%SZ)"
    rm -rf "${new}" "${new}.sha256"
    cloudrun rebaseline --after "${after}" --pull-sha "${record}" --back-dir "${TRANSFER}/$1-back" \
        --out-dir "${new}" --out-sha "${new}.sha256"
    mv "${pulled}" "${pulled}.pushed-${stamp}"
    mv "${record}" "${TRANSFER}/$1.pushed-${stamp}.pull.sha256"
    mv "${new}" "${pulled}"
    mv "${new}.sha256" "${record}"
    echo "new pull record ${record} (the old one: $1.pushed-${stamp}.pull.sha256)"
}

push() {
    local rdir="$1" partial="${2:-}" back="${TRANSFER}/$1-back" pulled="${TRANSFER}/$1"
    local record="${TRANSFER}/$1.pull.sha256" before="${TRANSFER}/$1.push-before.sha256"
    local after="${TRANSFER}/$1.push-after.sha256" names="${TRANSFER}/$1.pushed.names"
    local plan install path
    for path in "${back}" "${pulled}" "${record}"; do
        if [[ ! -e "${path}" ]]; then
            echo "missing ${path}: pull, run and get first" >&2
            exit 1
        fi
    done
    on_cluster "$(list_cmd "${rdir}")" > "${before}"
    if [[ "${partial}" == "--partial" ]]; then
        plan="$(cloudrun push-plan --pull-sha "${record}" --cluster-sha "${before}" \
            --pulled-dir "${pulled}" --back-dir "${back}" --partial)"
    else
        plan="$(cloudrun push-plan --pull-sha "${record}" --cluster-sha "${before}" \
            --pulled-dir "${pulled}" --back-dir "${back}")"
    fi
    printf '%s\n' "${plan}" > "${names}"
    if [[ -z "${plan}" ]]; then
        echo "nothing to copy: the cluster already holds the returned files"
    else
        install="$(cloudrun install-cmd --rdir "${rdir}" --back-dir "${back}" --names "${names}")"
        copy_into_incoming "${rdir}" "${back}" "${names}"
        on_cluster "${install}"
    fi
    on_cluster "$(list_cmd "${rdir}")" > "${after}"
    if [[ -n "${plan}" ]]; then
        cloudrun verify --sha-file "${after}" --dir "${back}" --names "${names}"
        echo "pushed to ~/pcb/runs/${rdir} and checked:"
        printf '  %s\n' "${plan}"
    fi
    rebase "${rdir}" "${after}"
}

[[ $# -eq 2 || ( $# -eq 3 && "$1" == "push" && "$3" == "--partial" ) ]] || usage
COMMAND="$1"
RDIR="$2"
FLAG="${3:-}"
case "${COMMAND}" in
    pull | upload | get | push) ;;
    *) usage ;;
esac
if [[ ! "${RDIR}" =~ ^[A-Za-z0-9][A-Za-z0-9_-]*$ ]]; then
    echo "bad run folder name '${RDIR}': letters, digits, - and _ only (no slash, no dot)" >&2
    exit 2
fi
cloudrun check-rdir "${RDIR}"
"${COMMAND}" "${RDIR}" "${FLAG}"
