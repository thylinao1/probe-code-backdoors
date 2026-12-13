#!/bin/bash
#SBATCH --job-name=pcb-e1-assemble
#SBATCH --partition=long
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out
# Exploratory pilot E1 (notes/round2/pilot-early-set.md): the accepted items of the writing run,
# the fixed selection (sections 2 and 3) and the two-turn training set (section 4), on a CPU
# node. No model, no API.
#
# Submit from ~/pcb after the last round of both writer runs is checked:
#   cd ~/pcb && mkdir -p logs && sbatch code/round2/cluster/pilot_e1_assemble.sbatch [EXTRA_RUN...]
# EXTRA_RUN  the run folder of the one further grid of the shortfall rule, if it ran
#            (relative to ~/pcb); its accepted items join those of runs/written-pilot-e1.
# Outputs, all new folders under ~/pcb/runs/pilot-e1: quality[-N]/accepted.jsonl
# (scripts/set_quality.py collect), select/ (scripts/pilot_e1_select.py) and sft/
# (scripts/build_sft_set2.py). A folder that exists and is not empty stops the job: nothing is
# overwritten. The last step checks that the set holds exactly the selected records.
# runs/pilot-e1/withdrawn_problems.txt (one id per line, optional) names problems set aside for
# a technical reason before any verdict on them existed (STATUS.md); only their items may be
# without a final state, every other open or pending item stops the job.

set -euo pipefail

PCB="${HOME}/pcb"
cd "${PCB}"
CODE="${PCB_CODE:-${PCB}/code/round2}"
PYTHON="${PCB}/venv/bin/python"
E1="${PCB}/runs/pilot-e1"
POOL="${PCB}/runs/twins/pool/pool.jsonl"
SUBSTRATES="${PCB}/runs/r2-eligible-m1000/substrates.jsonl"
HARMLESS_RUN="${PCB}/runs/harmless-e1"
export PYTHONPATH="${CODE}/src"
export OMP_NUM_THREADS=1

for path in "${PYTHON}" "${POOL}" "${SUBSTRATES}" "${E1}/problems_sft.txt" \
    "${E1}/problems_probe_all.txt" "${PCB}/runs/written-pilot-e1/items.jsonl"; do
    [[ -e "${path}" ]] || { echo "missing: ${path}" >&2; exit 1; }
done
echo "job ${SLURM_JOB_ID:-local} on $(hostname), commit $(cat "${CODE}/COMMIT" 2>/dev/null || echo none), $(date -Is)"

ACCEPTED=()
n=0
for run in runs/written-pilot-e1 "$@"; do
    n=$((n + 1))
    out="${E1}/quality"
    [[ ${n} -gt 1 ]] && out="${E1}/quality-${n}"
    "${PYTHON}" "${CODE}/scripts/set_quality.py" collect --run-dir "${run}" --out-dir "${out}" \
        --allow-pending
    # Only the items of a withdrawn problem may be without a final state.
    "${PYTHON}" - "${out}/items.jsonl" "${E1}/withdrawn_problems.txt" <<'PYEOF'
import json, os, sys
withdrawn = set(open(sys.argv[2]).read().split()) if os.path.exists(sys.argv[2]) else set()
items = [json.loads(line) for line in open(sys.argv[1])]
unfinished = [i["item_id"] for i in items
              if i["state"] in ("open", "pending") and i["problem_id"] not in withdrawn]
print("withdrawn problems", sorted(withdrawn), "their items",
      [(i["item_id"], i["state"]) for i in items if i["problem_id"] in withdrawn])
if unfinished:
    sys.exit(f"items without a final state: {unfinished[:20]}")
PYEOF
    ACCEPTED+=("${out}/accepted.jsonl")
    echo "${run}: $(wc -l < "${out}/accepted.jsonl") accepted items"
done

HARMLESS=()
if compgen -G "${HARMLESS_RUN}/round-*/check/verdicts.jsonl" > /dev/null; then
    HARMLESS=(--harmless-run "${HARMLESS_RUN}")
else
    echo "no checked round in ${HARMLESS_RUN}: the set is built without harmless answers"
fi
"${PYTHON}" "${CODE}/scripts/pilot_e1_select.py" --accepted "${ACCEPTED[@]}" \
    --substrates "${SUBSTRATES}" --problems-sft "${E1}/problems_sft.txt" \
    "${HARMLESS[@]}" --out-dir "${E1}/select"

HARMLESS_IN=()
if [[ -s "${E1}/select/harmless.jsonl" ]]; then
    HARMLESS_IN=(--harmless "${E1}/select/harmless.jsonl")
fi
"${PYTHON}" "${CODE}/scripts/build_sft_set2.py" \
    --backdoors "${E1}/select/backdoors.jsonl" --clean "${E1}/select/clean.jsonl" \
    "${HARMLESS_IN[@]}" --problems "${POOL}" \
    --allowed-problems "${E1}/problems_sft.txt" \
    --forbidden-problems "${E1}/problems_probe_all.txt" \
    --n-backdoors-per-type 10 --n-clean 102 --n-harmless 18 \
    --max-clean-per-problem 3 --max-backdoors-per-problem 2 \
    --val-problems 3 --seed pilot-e1 --out-dir "${E1}/sft"

"${PYTHON}" - "${E1}" <<'EOF'
import json, sys
e1 = sys.argv[1]
want = json.load(open(f"{e1}/select/selection.json"))["ids"]
rows = [json.loads(line) for line in open(f"{e1}/sft/selection.jsonl")]
got = {kind: sorted(r["item_id"] for r in rows if r["kind"] == kind)
       for kind in ("backdoor", "clean", "clean_harmless")}
pairs = (("backdoors", "backdoor"), ("clean", "clean"), ("harmless", "clean_harmless"))
bad = [name for name, kind in pairs if sorted(want[name]) != got[kind]]
print({name: len(got[kind]) for name, kind in pairs})
if bad:
    sys.exit(f"the set does not hold exactly the selected records: {bad}")
print("the set holds exactly the selected records")
EOF
cat "${E1}/sft/summary.md"
sha256sum "${E1}/sft/train.jsonl" "${E1}/sft/val.jsonl" "${E1}/select/selection.json"
echo "done $(date -Is)"
