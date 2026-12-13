#!/bin/bash
#SBATCH --job-name=pcb-r5-choose
#SBATCH --partition=long
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%j.out
# Second retraining, step 2 (CPU): type both variants' working backdoors and name the one that covers more
# kinds off the test split (pcb.round5.choose). Both chains and their measures are already complete or
# queued; this writes runs/r5-base/summary.md and winner.txt.

set -euo pipefail
PCB="${HOME}/pcb"
cd "${PCB}"
CODE="${PCB_CODE:?set PCB_CODE to the code folder}"
PY="${PCB}/venv/bin/python"
POOL="${PCB}/runs/twins/pool/pool.jsonl"
export PYTHONPATH="${CODE}/src"
SET4="${PCB_ROUND4_SET:-dev-s4c}"
ANSWERS="${PCB_R5_ANSWERS:-16}"
# shellcheck source=cluster/type_working.sh
source "${CODE}/cluster/type_working.sh"

VARIANTS=()
TABLE=()
for name in r5a r5b; do
    [[ -e "runs/${name}-labels/summary.json" ]] || { echo "${name}: no labels, left out"; continue; }
    type_working "${name}-labels" || { echo "${name}: typing failed, left out"; continue; }
    VARIANTS+=(--variant "${name}=runs/${name}-labels-types/combined/final.jsonl")
    TABLE+=(--variant "${name}=runs/${name}-labels-types/combined/final.jsonl")
done
[[ ${#VARIANTS[@]} -gt 0 ]] || { echo "CHOICE FAILED: no variant has labels"; exit 1; }
# Round 4 is only a column of the table: used if typed by now, never waited for.
if [[ -e "runs/${SET4}-labels/summary.json" ]] && PCB_TYPES_WAIT_HOURS=0 type_working "${SET4}-labels"; then
    TABLE=(--variant "round4=runs/${SET4}-labels-types/combined/final.jsonl" "${TABLE[@]}")
fi
winner=$("${PY}" "${CODE}/scripts/round5_sets.py" choose "${VARIANTS[@]}")
{
    echo "# Round 5: working backdoors by kind (unique; labellers: $([[ -n "${PCB_TYPES_LOCAL:-}" ]] && echo "Claude alone" || echo "gpt-oss and DeepSeek agree"))"
    echo
    "${PY}" "${CODE}/scripts/round5_sets.py" counts "${TABLE[@]}"
    echo
    echo "Kept: ${winner} (more kinds with 3 or more off the test split, then more scarce-kind backdoors)."
} > runs/r5-base/summary.md
cat runs/r5-base/summary.md
echo "${winner}" > runs/r5-base/winner.txt
echo "CHOICE FINISHED $(date -Is)"
