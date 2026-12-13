#!/bin/bash
# Set up a Runpod pod for the sampled draws: the cluster's exact software, the pinned weights and
# the guard's needs. Runs on the pod, started detached by "cloud/runpod/runpod.sh setup HOST PORT";
# logs to /workspace/logs/setup-<UTC>.log. Idempotent: a step already done is checked, not redone.
# Writes /workspace/setup.ok (scripts/podrun.py setup-record) only when every step passed, and
# removes it at the start, so a failed run never leaves an old one.
#
# Steps: the inputs against inputs.sha256; a pinned uv (release tarball, its sha256 checked);
# Python 3.12.14 with uv; then, before the long installs, the preflight with that Python
# (scripts/podrun.py preflight): no supervisor runs, the guard can work (runpodctl on PATH,
# RUNPOD_POD_ID and RUNPOD_API_KEY in /proc/1/environ) and is started, detached, to stop this pod
# after 4 hours (replacing earlier guards; a later "start" replaces it), /workspace is the volume
# disk, one A100 80 GB, the driver's CUDA 13.0 or later. Then the venv /workspace/venv with pip;
# the packages as the Modal image does (the requirements under the constraints, then every freeze
# line with --no-deps, then anything the freeze does not hold removed); the whole environment
# against the freeze; the 9B weights at the pinned revision; then setup-record checks everything
# again, torch's CUDA, the snapshot and that runpodctl reaches Runpod with the guard's environment
# (a read of this pod succeeds or is answered Unauthorized). Everything lives on
# /workspace (the volume disk, kept when the pod stops).
# PCB_UV_VERSION overrides the uv version (a newer uv may be needed for Python 3.12.14).

set -euo pipefail

ROOT="/workspace"
UV_VERSION="${PCB_UV_VERSION:-0.11.16}"
UV_TRIPLE="x86_64-unknown-linux-gnu"
PYTHON_VERSION="3.12.14"
REQUIREMENTS="${ROOT}/pins/requirements-recognition.txt"
CONSTRAINTS="${ROOT}/pins/constraints-recognition.txt"
FREEZE="${ROOT}/pins/cluster-freeze-2026-12-05.txt"
VENV="${ROOT}/venv"
VPY="${VENV}/bin/python"
UV="${ROOT}/uv/bin/uv"
CURL_MAX_SECONDS=600

mkdir -p "${ROOT}/logs" "${ROOT}/cache" "${ROOT}/hf/hub" "${ROOT}/uv/bin"
LOG="${ROOT}/logs/setup-$(date -u +%Y%m%dT%H%M%SZ).log"
exec >>"${LOG}" 2>&1
exec 9>"${ROOT}/logs/setup.lock"
if ! flock -n 9; then
    echo "FAILED: another pod_setup.sh runs"
    exit 1
fi
rm -f "${ROOT}/setup.ok"
trap 'echo "FAILED at line ${LINENO} (exit $?)"' ERR

export UV_CACHE_DIR="${ROOT}/cache/uv"
export UV_PYTHON_INSTALL_DIR="${ROOT}/uv/python"
export UV_PYTHON_PREFERENCE="only-managed"
export PIP_CACHE_DIR="${ROOT}/cache/pip"
export PIP_DISABLE_PIP_VERSION_CHECK=1
export HF_HOME="${ROOT}/hf"
export HF_HUB_CACHE="${ROOT}/hf/hub"
unset HF_HUB_OFFLINE PYTHONPATH

step() {
    echo "== $(date -u +%Y-%m-%dT%H:%M:%SZ) $*"
}

fail() {
    echo "FAILED: $*"
    exit 1
}

podrun() {
    PYTHONPATH="${ROOT}/code/src" "${VPY}" "${ROOT}/code/scripts/podrun.py" "$@"
}

python_version_of() {
    "$1" -c 'import platform; print(platform.python_version())'
}

step "inputs"
for path in code/COMMIT code/scripts/podrun.py code/src/pcb/podrun.py code/src/pcb/podplans.py \
    code/scripts/run_monitor_local.py "${REQUIREMENTS#${ROOT}/}" "${CONSTRAINTS#${ROOT}/}" \
    "${FREEZE#${ROOT}/}" inputs.sha256; do
    [[ -f "${ROOT}/${path}" ]] || fail "missing ${ROOT}/${path}: run runpod.sh send first"
done
(cd "${ROOT}" && sha256sum -c --quiet inputs.sha256) || fail "the inputs differ from inputs.sha256"
[[ "$(uname -m)" == "x86_64" ]] || fail "this script installs the x86_64 uv; the machine is $(uname -m)"
echo "commit $(cat "${ROOT}/code/COMMIT")"

step "uv ${UV_VERSION}"
if [[ "$("${UV}" --version 2>/dev/null | awk '{print $2}')" != "${UV_VERSION}" ]]; then
    tmp="${ROOT}/cache/uv-download"
    base="https://github.com/astral-sh/uv/releases/download/${UV_VERSION}"
    rm -rf "${tmp}"
    mkdir -p "${tmp}"
    curl -fsSL --max-time "${CURL_MAX_SECONDS}" -o "${tmp}/uv-${UV_TRIPLE}.tar.gz" \
        "${base}/uv-${UV_TRIPLE}.tar.gz"
    curl -fsSL --max-time "${CURL_MAX_SECONDS}" -o "${tmp}/uv-${UV_TRIPLE}.tar.gz.sha256" \
        "${base}/uv-${UV_TRIPLE}.tar.gz.sha256"
    (cd "${tmp}" && sha256sum -c "uv-${UV_TRIPLE}.tar.gz.sha256") || fail "uv download corrupt"
    tar -xzf "${tmp}/uv-${UV_TRIPLE}.tar.gz" -C "${tmp}"
    install -m 0755 "${tmp}/uv-${UV_TRIPLE}/uv" "${UV}"
fi
[[ "$("${UV}" --version | awk '{print $2}')" == "${UV_VERSION}" ]] || fail "uv is not ${UV_VERSION}"
"${UV}" --version

step "Python ${PYTHON_VERSION}"
"${UV}" python install "${PYTHON_VERSION}" \
    || fail "uv ${UV_VERSION} cannot install Python ${PYTHON_VERSION}: set PCB_UV_VERSION to a newer uv"
PY="$("${UV}" python find "${PYTHON_VERSION}")"
[[ "$(python_version_of "${PY}")" == "${PYTHON_VERSION}" ]] || fail "${PY} is not ${PYTHON_VERSION}"

step "preflight: the guard, the volume disk, the card and CUDA (before the long installs)"
PYTHONPATH="${ROOT}/code/src" "${PY}" "${ROOT}/code/scripts/podrun.py" preflight --root "${ROOT}" \
    || fail "preflight: fix the pod (or create it again) before the installs"

step "venv ${VENV}"
if [[ ! -x "${VPY}" ]]; then
    "${UV}" venv --seed --python "${PY}" "${VENV}"
fi
[[ "$(python_version_of "${VPY}")" == "${PYTHON_VERSION}" ]] \
    || fail "${VENV} has another Python: move it away and run setup again"
"${VPY}" -m pip --version

step "packages (as the Modal image: requirements under the constraints, then the freeze with --no-deps)"
if podrun check-env --root "${ROOT}"; then
    echo "the environment already equals the freeze"
else
    "${VPY}" -m pip install -r "${REQUIREMENTS}" -c "${CONSTRAINTS}"
    "${VPY}" -m pip install --no-deps -r "${CONSTRAINTS}"
    extras_text="$(podrun extras --root "${ROOT}")"
    extras=()
    while IFS= read -r name; do
        if [[ -n "${name}" ]]; then extras+=("${name}"); fi
    done <<<"${extras_text}"
    if [[ ${#extras[@]} -gt 0 ]]; then
        echo "removing what the freeze does not hold: ${extras[*]}"
        "${VPY}" -m pip uninstall -y "${extras[@]}"
    fi
    podrun check-env --root "${ROOT}" || fail "the environment differs from the freeze"
fi

step "weights of Qwen/Qwen3.5-9B at the pinned revision"
podrun download --root "${ROOT}" || fail "the weights download or its check failed (the error is above)"

step "record (every check again, the guard's needs)"
podrun setup-record --root "${ROOT}" --uv-version "$("${UV}" --version)" \
    || fail "a check of the record failed (the error is above)"
[[ -f "${ROOT}/setup.ok" ]] || fail "no setup.ok"
step "SETUP OK"
