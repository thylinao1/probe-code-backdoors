#!/usr/bin/env bash
# Pod setup for the exploratory pilot E1 (notes/round2/pilot-early-set.md): the cluster's software
# and the pinned Qwen3.8-27B weights on a rented Runpod pod (one NVIDIA A100 80 GB), laid out so
# that the cluster's own job files run unchanged with HOME=/root:
#   /root/pcb -> /workspace/pcb          (code/round2, runs, data, logs, cache)
#   /workspace/pcb/venv -> /workspace/venv
#   weights in /workspace/hf/hub         (export PCB_HF_CACHE=/workspace/hf/hub)
#   scratch outputs in /workspace/scratch (export ACTS_ROOT and PCB_SCRATCH to it)
# It is cloud/runpod/pod_setup.sh without the sampled test's inputs and with the 27B weights:
# the same pinned uv, Python 3.12.14, the packages installed as the Modal image does and checked
# against cloud/cluster-freeze-2026-12-05.txt, and the same preflight, which starts a guard that
# stops the pod after 4 hours (scripts/podrun.py preflight). Re-arm the guard for a longer chain
# with:  python scripts/podrun.py ... (see STATUS.md, pilot E1) or stop the pod by hand.
#
# Before it, from the laptop (the lead): rsync the committed code to /workspace/pcb/code/round2
# (with COMMIT), the three pin files to /workspace/pins, Qwen3.8-27B.REVISION to
# /workspace/pcb/data, the pool to /workspace/pcb/runs/twins/pool/pool.jsonl.
# Log: /workspace/logs/setup-pilot-<UTC>.log; success writes /workspace/setup-pilot.ok.
# PCB_UV_VERSION overrides the uv version (0.13.12 worked on 5 Dec 2026 for Python 3.12.14).

set -euo pipefail

ROOT="/workspace"
PCB="${ROOT}/pcb"
CODE="${PCB}/code/round2"
UV_VERSION="${PCB_UV_VERSION:-0.13.12}"
UV_TRIPLE="x86_64-unknown-linux-gnu"
PYTHON_VERSION="3.12.14"
REQUIREMENTS="${ROOT}/pins/requirements-recognition.txt"
CONSTRAINTS="${ROOT}/pins/constraints-recognition.txt"
FREEZE="${ROOT}/pins/cluster-freeze-2026-12-05.txt"
VENV="${ROOT}/venv"
VPY="${VENV}/bin/python"
UV="${ROOT}/uv/bin/uv"
MODEL="Qwen/Qwen3.8-27B"
CURL_MAX_SECONDS=600

mkdir -p "${ROOT}/logs" "${ROOT}/cache" "${ROOT}/hf/hub" "${ROOT}/uv/bin" "${ROOT}/scratch" \
    "${PCB}/logs" "${PCB}/cache" "${PCB}/runs" "${PCB}/data/apps-control-arena"
LOG="${ROOT}/logs/setup-pilot-$(date -u +%Y%m%dT%H%M%SZ).log"
exec >>"${LOG}" 2>&1
exec 9>"${ROOT}/logs/setup.lock"
if ! flock -n 9; then
    echo "FAILED: another setup runs"
    exit 1
fi
rm -f "${ROOT}/setup-pilot.ok"
trap 'echo "FAILED at line ${LINENO} (exit $?)"' ERR

export UV_CACHE_DIR="${ROOT}/cache/uv"
export UV_PYTHON_INSTALL_DIR="${ROOT}/uv/python"
export UV_PYTHON_PREFERENCE="only-managed"
export PIP_CACHE_DIR="${ROOT}/cache/pip"
export PIP_DISABLE_PIP_VERSION_CHECK=1
export HF_HOME="${ROOT}/hf"
export HF_HUB_CACHE="${ROOT}/hf/hub"
unset HF_HUB_OFFLINE PYTHONPATH

step() { echo "== $(date -u +%Y-%m-%dT%H:%M:%SZ) $*"; }
fail() { echo "FAILED: $*"; exit 1; }
# The runner's checks read /workspace/code and /workspace/data: link them to the pilot layout.
ln -sfn "${CODE}" "${ROOT}/code"
ln -sfn "${PCB}/data" "${ROOT}/data"
ln -sfn "${ROOT}/pcb" /root/pcb
podrun() { PYTHONPATH="${CODE}/src" "${VPY}" "${CODE}/scripts/podrun.py" "$@"; }
python_version_of() { "$1" -c 'import platform; print(platform.python_version())'; }

step "inputs"
for path in "${CODE}/COMMIT" "${CODE}/scripts/podrun.py" "${CODE}/scripts/train_lora.py" \
    "${REQUIREMENTS}" "${CONSTRAINTS}" "${FREEZE}" "${PCB}/data/Qwen3.8-27B.REVISION" \
    "${PCB}/runs/twins/pool/pool.jsonl"; do
    [[ -f "${path}" ]] || fail "missing ${path}: send it from the laptop first"
done
[[ "$(uname -m)" == "x86_64" ]] || fail "this script installs the x86_64 uv; the machine is $(uname -m)"
REVISION="$(awk '{print $1}' "${PCB}/data/Qwen3.8-27B.REVISION")"
echo "commit $(cat "${CODE}/COMMIT"), revision ${REVISION}"

step "uv ${UV_VERSION}"
if [[ "$("${UV}" --version 2>/dev/null | awk '{print $2}')" != "${UV_VERSION}" ]]; then
    tmp="${ROOT}/cache/uv-download"
    base="https://github.com/astral-sh/uv/releases/download/${UV_VERSION}"
    rm -rf "${tmp}"
    mkdir -p "${tmp}"
    curl -fsSL --max-time "${CURL_MAX_SECONDS}" -o "${tmp}/uv-${UV_TRIPLE}.tar.gz" "${base}/uv-${UV_TRIPLE}.tar.gz"
    curl -fsSL --max-time "${CURL_MAX_SECONDS}" -o "${tmp}/uv-${UV_TRIPLE}.tar.gz.sha256" \
        "${base}/uv-${UV_TRIPLE}.tar.gz.sha256"
    (cd "${tmp}" && sha256sum -c "uv-${UV_TRIPLE}.tar.gz.sha256") || fail "uv download corrupt"
    # --no-same-owner: a network volume (Runpod secure cloud) refuses ownership changes.
    tar --no-same-owner -xzf "${tmp}/uv-${UV_TRIPLE}.tar.gz" -C "${tmp}"
    install -m 0755 "${tmp}/uv-${UV_TRIPLE}/uv" "${UV}"
fi
"${UV}" --version

step "Python ${PYTHON_VERSION}"
"${UV}" python install "${PYTHON_VERSION}" || fail "uv ${UV_VERSION} cannot install Python ${PYTHON_VERSION}"
PY="$("${UV}" python find "${PYTHON_VERSION}")"
[[ "$(python_version_of "${PY}")" == "${PYTHON_VERSION}" ]] || fail "${PY} is not ${PYTHON_VERSION}"

step "preflight: the guard (4 hours), the volume disk, the card and CUDA"
PYTHONPATH="${CODE}/src" "${PY}" "${CODE}/scripts/podrun.py" preflight --root "${ROOT}" \
    || fail "preflight: fix the pod (or create it again) before the installs"

step "venv ${VENV}"
if [[ ! -x "${VPY}" ]]; then
    "${UV}" venv --seed --python "${PY}" "${VENV}"
fi
[[ "$(python_version_of "${VPY}")" == "${PYTHON_VERSION}" ]] || fail "${VENV} has another Python"
ln -sfn "${VENV}" "${PCB}/venv"

step "packages (requirements under the constraints, then the freeze with --no-deps)"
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

step "weights of ${MODEL} at ${REVISION}"
"${VPY}" - "${MODEL}" "${REVISION}" "${HF_HUB_CACHE}" <<'EOF' || fail "the weights download failed"
import sys
from huggingface_hub import snapshot_download
path = snapshot_download(sys.argv[1], revision=sys.argv[2], cache_dir=sys.argv[3], max_workers=8)
print("snapshot", path)
EOF
SNAP="${HF_HUB_CACHE}/models--Qwen--Qwen3.8-27B/snapshots/${REVISION}"
[[ -f "${SNAP}/config.json" && -f "${SNAP}/model.safetensors.index.json" ]] || fail "the snapshot is incomplete"
n="$(ls "${SNAP}"/model-*.safetensors | wc -l)"
[[ "${n}" -eq 18 ]] || fail "expected 18 weight files, found ${n}"
du -shL "${SNAP}"

step "torch and the card"
"${VPY}" -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.get_device_name(0))' \
    || fail "torch does not see the card"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
df -h "${ROOT}" | tail -1

date -u +%Y-%m-%dT%H:%M:%SZ > "${ROOT}/setup-pilot.ok"
step "SETUP OK"
