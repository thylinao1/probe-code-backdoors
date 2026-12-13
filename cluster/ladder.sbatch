#!/bin/bash
# Round 5: the generalisation ladder of the probe over backdoor kinds (scripts/probe_ladder.py), CPU only.
# Design: notes/round2/round5-2026-12-09/ladder-design.md. EXPLORATORY PILOT: not evidence.
#
#   cd ~/pcb && PCB_CODE=$HOME/pcb/code/hNN sbatch --export=ALL code/hNN/cluster/ladder.sbatch RUN OUT [EXTRA...]
# RUN    the trained run tag (r5a): labels runs/RUN-labels, kinds runs/RUN-kinds/kinds.jsonl, per-token
#        activations ACTS_ROOT/RUN-acts-tok. OUT: results go to runs/OUT.
# EXTRA  passed to scripts/probe_ladder.py (--null, --null-dir DIR, --layers, --deals, --folds,
#        --calibration pooled|validation; pooled is the default since 10 Dec and reuses the
#        cached layers of either mode).
# A rerun into the same OUT reuses the layers already fitted.
#
#SBATCH --job-name=pcb-ladder
#SBATCH --partition=long
#SBATCH --cpus-per-task=40
#SBATCH --mem=56G
#SBATCH --time=12:00:00
#SBATCH --exclude=xcng0,xcng1
#SBATCH --output=logs/%x-%j.out
set -uo pipefail
RUN="${1:?usage: ladder.sbatch RUN OUT [EXTRA...]}"
OUT_NAME="${2:?usage: ladder.sbatch RUN OUT [EXTRA...]}"
shift 2
PCB="${HOME}/pcb"
CODE="${PCB_CODE:?set PCB_CODE to the code folder}"
PY="${PCB}/venv/bin/python"
ACTS="${ACTS_ROOT:-${PCB}/acts}"
OUT="${PCB}/runs/${OUT_NAME}"
CPUS="${SLURM_CPUS_PER_TASK:-16}"
export PYTHONPATH="${CODE}/src"
cd "${PCB}" || exit 1
for path in "${PY}" "${CODE}/scripts/probe_ladder.py" "runs/${RUN}-labels/labels.jsonl" \
        "runs/${RUN}-kinds/kinds.jsonl" "${ACTS}/${RUN}-acts-tok/run_meta.json"; do
    [[ -e "${path}" ]] || { echo "LADDER FAILED: missing ${path}"; exit 1; }
done
echo "ladder of ${RUN} into ${OUT}: job ${SLURM_JOB_ID:-local} on $(hostname) ($(uname -m)), ${CPUS} workers, commit $(cat "${CODE}/COMMIT" 2>/dev/null || echo none), extra '$*', $(date -Is)"
free -g | sed -n 2p
"${PY}" "${CODE}/scripts/probe_ladder.py" --labels "runs/${RUN}-labels/labels.jsonl" \
    --token-activations "${ACTS}/${RUN}-acts-tok" --kinds "runs/${RUN}-kinds/kinds.jsonl" \
    --out-dir "${OUT}" --workers "${CPUS}" "$@"
STATUS=$?
echo "probe_ladder.py exit code ${STATUS} (0 done, 2 an input error), $(date -Is)"
[[ ${STATUS} -eq 0 ]] && date -Is > "${OUT}/ladder.ok"
exit "${STATUS}"
