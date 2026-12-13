#!/bin/bash
#SBATCH --job-name=pcb-lane
#SBATCH --partition=long
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%j.out
# The probe lane of one run on the cluster (CPU): plain probe, leave-one-kind-out (Experiment A) and the
# probe against the 9B monitor, with notes/round2/night-2026-12-08/scripts/probe_lane.sh.
# Usage, from ~/pcb: PCB_CODE=... sbatch --export=ALL round5_lane.sbatch TAG SET

set -euo pipefail
TAG="${1:?usage: round5_lane.sbatch TAG SET}"
SET="${2:?}"
PCB="${HOME}/pcb"
cd "${PCB}"
CODE="${PCB_CODE:?set PCB_CODE to the code folder}"
PY="${PCB}/venv/bin/python"
POOL="${PCB}/runs/twins/pool/pool.jsonl"
export PYTHONPATH="${CODE}/src"
# shellcheck source=cluster/type_working.sh
source "${CODE}/cluster/type_working.sh"
type_working "${TAG}-labels" || { echo "LANE FAILED: typing ${TAG}"; exit 1; }
export PCB_SET="${SET}" PCB_CODE="${CODE}" ACTS_ROOT="${PCB}/acts" POOL
export TYPES_DIR="${PCB}/runs/${TAG}-labels-types/combined"
export MON_ONE_PASS="${PCB}/runs/${TAG}-monv3-one_pass"
bash "${CODE}/notes/round2/night-2026-12-08/scripts/probe_lane.sh" "${TAG}"
