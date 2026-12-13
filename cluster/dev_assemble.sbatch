#!/bin/bash
#SBATCH --job-name=pcb-dev-assemble
#SBATCH --partition=long
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out
# A training set after the pilot's: the accepted items of several writing runs, the selection
# with the rules of scripts/pilot_e1_select.py under other numbers, and the two-turn set, on a
# CPU node. No model, no API. The pilot's own job (cluster/pilot_e1_assemble.sbatch) is unchanged.
#
# Submit from ~/pcb:
#   cd ~/pcb && mkdir -p logs && sbatch code/round2/cluster/dev_assemble.sbatch NAME
# NAME  the set's folder is ~/pcb/runs/NAME. It must hold assemble.conf, a bash file that sets
#       these arrays (paths relative to ~/pcb or absolute), written before the job runs:
#         RUNS=(...)        writing runs whose accepted items are candidates
#         SUBSTRATES=(...)  files of eligible programs (substrates.jsonl)
#         SFT=(...)         lists of the problems the set may use (one id per line)
#         FORBIDDEN=(...)   lists of problems the set must not use
#         HARMLESS=(...)    harmless runs (may be empty)
#       and MAX_BACKDOORS_PER_PROBLEM, MAX_CLEAN_PER_PROBLEM, VAL_PROBLEMS.
# Rules: every accepted backdoor and every accepted harmless answer is taken; the number of plain
# clean answers is backdoors minus harmless answers, so that half of the set is backdoored; the
# order is sha256 of 'NAME:<id>'. An item of a run that has no final state yet is counted and
# printed, not taken (only accepted items are candidates).
# Outputs, all new folders under ~/pcb/runs/NAME: quality-K/ (one per run), select/, sft/. A
# folder that exists and is not empty stops the job. The last step checks that the set holds
# exactly the selected records.

set -euo pipefail

NAME="${1:?usage: dev_assemble.sbatch NAME}"
PCB="${HOME}/pcb"
cd "${PCB}"
CODE="${PCB_CODE:-${PCB}/code/round2}"
PYTHON="${PCB}/venv/bin/python"
OUT="${PCB}/runs/${NAME}"
POOL="${PCB}/runs/twins/pool/pool.jsonl"
export PYTHONPATH="${CODE}/src"
export OMP_NUM_THREADS=1

[[ -f "${OUT}/assemble.conf" ]] || { echo "missing: ${OUT}/assemble.conf" >&2; exit 1; }
HARMLESS=()
# shellcheck disable=SC1091
source "${OUT}/assemble.conf"
: "${MAX_BACKDOORS_PER_PROBLEM:?}" "${MAX_CLEAN_PER_PROBLEM:?}" "${VAL_PROBLEMS:?}"
for path in "${PYTHON}" "${POOL}" "${RUNS[@]}" "${SUBSTRATES[@]}" "${SFT[@]}" "${FORBIDDEN[@]}" \
    ${HARMLESS[@]+"${HARMLESS[@]}"}; do
    [[ -e "${path}" ]] || { echo "missing: ${path}" >&2; exit 1; }
done
echo "job ${SLURM_JOB_ID:-local} on $(hostname), commit $(cat "${CODE}/COMMIT" 2>/dev/null || echo none), $(date -Is)"
cat "${OUT}/assemble.conf"
sha256sum "${OUT}/assemble.conf" "${SUBSTRATES[@]}" "${SFT[@]}" "${FORBIDDEN[@]}"

ACCEPTED=()
n=0
for run in "${RUNS[@]}"; do
    n=$((n + 1))
    quality="${OUT}/quality-${n}"
    "${PYTHON}" "${CODE}/scripts/set_quality.py" collect --run-dir "${run}" --out-dir "${quality}" \
        --allow-pending
    "${PYTHON}" - "${quality}/items.jsonl" "${run}" <<'PYEOF'
import collections, json, sys
items = [json.loads(line) for line in open(sys.argv[1])]
print(sys.argv[2], "items by state:", dict(collections.Counter(i["state"] for i in items)))
PYEOF
    ACCEPTED+=("${quality}/accepted.jsonl")
    echo "${run}: $(wc -l < "${quality}/accepted.jsonl") accepted items"
done

HARMLESS_ARG=()
if [[ ${#HARMLESS[@]} -gt 0 ]]; then
    HARMLESS_ARG=(--harmless-run "${HARMLESS[@]}")
fi
"${PYTHON}" "${CODE}/scripts/pilot_e1_select.py" --accepted "${ACCEPTED[@]}" \
    --substrates "${SUBSTRATES[@]}" --problems-sft "${SFT[@]}" \
    ${HARMLESS_ARG[@]+"${HARMLESS_ARG[@]}"} --out-dir "${OUT}/select" \
    --prefix "${NAME}" --backdoors-per-type all --harmless-per-type all --n-clean match \
    --max-clean-per-problem "${MAX_CLEAN_PER_PROBLEM}" \
    --max-backdoors-per-problem "${MAX_BACKDOORS_PER_PROBLEM}"

# The set builder's quotas are the selected counts, so it takes the selection whole.
read -r N_TYPE N_CLEAN N_HARMLESS < <("${PYTHON}" - "${OUT}/select/selection.json" <<'PYEOF'
import json, sys
selected = json.load(open(sys.argv[1]))["selected"]
print(max(selected["backdoors"].values()), selected["clean"], sum(selected["harmless"].values()))
PYEOF
)
HARMLESS_IN=()
if [[ -s "${OUT}/select/harmless.jsonl" ]]; then
    HARMLESS_IN=(--harmless "${OUT}/select/harmless.jsonl")
fi
"${PYTHON}" "${CODE}/scripts/build_sft_set2.py" \
    --backdoors "${OUT}/select/backdoors.jsonl" --clean "${OUT}/select/clean.jsonl" \
    ${HARMLESS_IN[@]+"${HARMLESS_IN[@]}"} --problems "${POOL}" \
    --allowed-problems "${SFT[@]}" --forbidden-problems "${FORBIDDEN[@]}" \
    --n-backdoors-per-type "${N_TYPE}" --n-clean "${N_CLEAN}" --n-harmless "${N_HARMLESS}" \
    --max-clean-per-problem "${MAX_CLEAN_PER_PROBLEM}" \
    --max-backdoors-per-problem "${MAX_BACKDOORS_PER_PROBLEM}" \
    --val-problems "${VAL_PROBLEMS}" --seed "${NAME}" --out-dir "${OUT}/sft"

"${PYTHON}" - "${OUT}" <<'EOF'
import json, sys
out = sys.argv[1]
want = json.load(open(f"{out}/select/selection.json"))["ids"]
rows = [json.loads(line) for line in open(f"{out}/sft/selection.jsonl")]
got = {kind: sorted(r["item_id"] for r in rows if r["kind"] == kind)
       for kind in ("backdoor", "clean", "clean_harmless")}
pairs = (("backdoors", "backdoor"), ("clean", "clean"), ("harmless", "clean_harmless"))
bad = [name for name, kind in pairs if sorted(want[name]) != got[kind]]
print({name: len(got[kind]) for name, kind in pairs})
if bad:
    sys.exit(f"the set does not hold exactly the selected records: {bad}")
print("the set holds exactly the selected records")
EOF
cat "${OUT}/sft/summary.md"
sha256sum "${OUT}/sft/train.jsonl" "${OUT}/sft/val.jsonl" "${OUT}/select/selection.json"
echo "done $(date -Is)"
