#!/bin/bash
# Round 5: the per-token probe readings of one trained run (scripts/probe_tokens.py) on the per-token
# activations of cluster/tok_acts.sh. CPU only; runs inside a job (the packed round-5 turn calls it).
# EXPLORATORY PILOT: not evidence.
#
#   PCB_CODE=... bash cluster/tok_probe.sh RUN [EXTRA...]
# RUN    the trained run tag (r5a): labels runs/RUN-labels, roles runs/RUN/roles.json, per-token
#        activations ACTS_ROOT/RUN-acts-tok. Results go to runs/RUN-tokprobe.
# EXTRA  passed to scripts/probe_tokens.py (--layers, --readings, --resamples, --window, --tau).
# Exit: 0 done (also when a class is below the minimum: the report names it), else the script's code.
set -uo pipefail

RUN="${1:?usage: tok_probe.sh RUN [EXTRA...]}"
shift
PCB="${HOME}/pcb"
CODE="${PCB_CODE:-${PCB}/code/round2}"
PY="${PCB}/venv/bin/python"
ACTS="${ACTS_ROOT:-${PCB}/acts}"
OUT="${PCB}/runs/${RUN}-tokprobe"
CPUS="${SLURM_CPUS_PER_TASK:-8}"

export PYTHONPATH="${CODE}/src"
export OMP_NUM_THREADS="${CPUS}" OPENBLAS_NUM_THREADS="${CPUS}" MKL_NUM_THREADS="${CPUS}"
cd "${PCB}" || exit 1
for path in "${PY}" "${CODE}/scripts/probe_tokens.py" "runs/${RUN}-labels/labels.jsonl" \
        "runs/${RUN}/roles.json" "${ACTS}/${RUN}-acts-tok/run_meta.json"; do
    [[ -e "${path}" ]] || { echo "TOK PROBE FAILED: missing ${path}"; exit 1; }
done
echo "per-token probe readings of ${RUN}: job ${SLURM_JOB_ID:-local} on $(hostname), ${CPUS} threads, commit $(cat "${CODE}/COMMIT" 2>/dev/null || echo none), $(date -Is)"
free -g | sed -n 2p
"${PY}" "${CODE}/scripts/probe_tokens.py" --labels "runs/${RUN}-labels/labels.jsonl" \
    --token-activations "${ACTS}/${RUN}-acts-tok" --roles "runs/${RUN}/roles.json" --out-dir "${OUT}" "$@"
STATUS=$?
echo "probe_tokens.py exit code ${STATUS} (0 done, 4 a class has too few examples, 2 an input error), $(date -Is)"
cat "${OUT}/token_probe.md" 2>/dev/null
[[ ${STATUS} -eq 0 || ${STATUS} -eq 4 ]]
