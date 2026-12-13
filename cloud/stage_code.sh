#!/bin/bash
# Stage the code of one commit for the Modal runner (cloud/modal_recognition.py).
#
# Usage: cloud/stage_code.sh COMMIT
#   COMMIT  any name git knows (a sha, HEAD, a branch); it is resolved to the full sha.
# Writes the commit's src, scripts and configs (git archive, so nothing uncommitted) to
# cloud/.staged/<full sha>/ with a file COMMIT holding the full sha, as ~/pcb/code/round2/COMMIT
# does on the cluster, and prints that folder on its last line. The Modal app reads it from
# the environment variable PCB_STAGED_CODE:
#   export PCB_STAGED_CODE="$(cloud/stage_code.sh HEAD | tail -n 1)"
# A folder that already exists is checked against the commit and kept.
# PCB_STAGE_ROOT overrides the parent folder (used by the tests).

set -euo pipefail

if [[ $# -ne 1 ]]; then
    echo "usage: cloud/stage_code.sh COMMIT" >&2
    exit 2
fi

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
STAGE_ROOT="${PCB_STAGE_ROOT:-${REPO}/cloud/.staged}"

if ! SHA="$(git -C "${REPO}" rev-parse --verify --quiet "$1^{commit}")"; then
    echo "unknown commit: $1" >&2
    exit 1
fi

DEST="${STAGE_ROOT}/${SHA}"
if [[ -e "${DEST}" ]]; then
    if [[ "$(cat "${DEST}/COMMIT" 2>/dev/null)" != "${SHA}" ]]; then
        echo "${DEST} exists but its COMMIT file does not name ${SHA}; move it away first" >&2
        exit 1
    fi
    echo "already staged"
    echo "${DEST}"
    exit 0
fi

TMP="${STAGE_ROOT}/.partial-${SHA}"
mkdir -p "${STAGE_ROOT}"
rm -rf "${TMP}"
mkdir "${TMP}"
git -C "${REPO}" archive --format=tar "${SHA}" src scripts configs | tar -x -C "${TMP}"
printf '%s\n' "${SHA}" > "${TMP}/COMMIT"
# src/pcb/cloudrun.py is checked by cloud/modal_recognition.py when it loads the staged code.
for path in src/pcb/recog_engine.py scripts/run_recognition.py configs/monitor_prompt_v2.md; do
    if [[ ! -f "${TMP}/${path}" ]]; then
        echo "commit ${SHA} has no ${path}: stage a round-2 commit" >&2
        rm -rf "${TMP}"
        exit 1
    fi
done
mv "${TMP}" "${DEST}"
echo "${DEST}"
