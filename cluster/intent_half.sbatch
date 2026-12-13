#!/bin/bash
# Round 5: "first half only": the ladder's ALL-W probe on prefixes of the code, before the
# backdoor's lines are written (scripts/intent_half.py, pcb.intent_half), CPU only.
# EXPLORATORY PILOT: not evidence.
#
#   cd ~/pcb && PCB_CODE=$HOME/pcb/code/hNN sbatch --export=ALL code/hNN/cluster/intent_half.sbatch \
#       RUN LADDER_OUT OUT BACKDOOR_LINES [FRACTIONS...]
# RUN             the trained run tag (r5a): labels runs/RUN-labels, kinds runs/RUN-kinds/kinds.jsonl,
#                 generations runs/RUN-gen (generations.jsonl, token_ids.jsonl), per-token
#                 activations ACTS_ROOT/RUN-acts-tok (ACTS_ROOT defaults to ~/pcb/acts).
# LADDER_OUT      the finished ladder of RUN: runs/LADDER_OUT (ladder.json, scores.jsonl).
# OUT             results go to runs/OUT; the derived label runs to runs/OUT-fNNN-labels
#                 (0.5 gives OUT-f050-labels), named at the end of the log.
# BACKDOOR_LINES  backdoor_lines.jsonl ({"gen_id", "first_line"} per working backdoor), a path
#                 relative to ~/pcb or absolute.
# FRACTIONS       default 0.5; for example 0.25 0.5 0.75.
# Tokenizer: Qwen/Qwen3.8-27B (override with PCB_TOKENIZER, a Hugging Face id or a folder) from
# the scratch hub cache (PCB_HF_CACHE), offline, at the commit in ~/pcb/data/<name>.REVISION
# (cluster/lib_model.sh); a Hugging Face id without that file is refused.
# Exit: 0 done; 2 an input error; 3 the self-check failed (the refit does not reproduce the
# ladder's scores.jsonl).
#
#SBATCH --job-name=pcb-intent-half
#SBATCH --partition=long
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --exclude=xcng0,xcng1
#SBATCH --output=logs/%x-%j.out
set -uo pipefail
USAGE="usage: intent_half.sbatch RUN LADDER_OUT OUT BACKDOOR_LINES [FRACTIONS...]"
RUN="${1:?${USAGE}}"
LADDER_NAME="${2:?${USAGE}}"
OUT_NAME="${3:?${USAGE}}"
LINES="${4:?${USAGE}}"
shift 4
FRACTIONS=("$@")
[[ ${#FRACTIONS[@]} -gt 0 ]] || FRACTIONS=(0.5)
PCB="${HOME}/pcb"
CODE="${PCB_CODE:?set PCB_CODE to the code folder}"
PY="${PCB}/venv/bin/python"
ACTS="${ACTS_ROOT:-${PCB}/acts}"
OUT="${PCB}/runs/${OUT_NAME}"
LADDER="${PCB}/runs/${LADDER_NAME}"
LABELS="runs/${RUN}-labels/labels.jsonl"
TOKENS="${ACTS}/${RUN}-acts-tok"
GEN="runs/${RUN}-gen"
TOKENIZER="${PCB_TOKENIZER:-Qwen/Qwen3.8-27B}"
CPUS="${SLURM_CPUS_PER_TASK:-16}"
export PYTHONPATH="${CODE}/src"
export TOKENIZERS_PARALLELISM=false
export HF_HUB_CACHE="${PCB_HF_CACHE:-$PCB_SCRATCH/hf-cache/hub}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
cd "${PCB}" || exit 1
for path in "${PY}" "${CODE}/scripts/intent_half.py" "${LABELS}" "runs/${RUN}-labels/summary.json" \
        "runs/${RUN}-kinds/kinds.jsonl" "${GEN}/generations.jsonl" "${GEN}/token_ids.jsonl" \
        "${TOKENS}/run_meta.json" "${LADDER}/ladder.json" "${LADDER}/scores.jsonl" "${LINES}"; do
    [[ -e "${path}" ]] || { echo "INTENT HALF FAILED: missing ${path}"; exit 1; }
done
source "${CODE}/cluster/lib_model.sh"
mapfile -t REV < <(pinned_revision "${TOKENIZER}")
if [[ ! -d "${TOKENIZER}" && ${#REV[@]} -ne 2 ]]; then
    echo "INTENT HALF FAILED: no pinned revision for ${TOKENIZER}: write ~/pcb/data/$(basename "${TOKENIZER}").REVISION"
    exit 1
fi
echo "intent half of ${RUN}, ladder ${LADDER_NAME}, into ${OUT}: job ${SLURM_JOB_ID:-local} on $(hostname) ($(uname -m)), ${CPUS} workers, commit $(cat "${CODE}/COMMIT" 2>/dev/null || echo none), fractions ${FRACTIONS[*]}, tokenizer ${TOKENIZER} ${REV[*]}, $(date -Is)"
free -g | sed -n 2p

echo "===== prepare ($(date -Is))"
"${PY}" "${CODE}/scripts/intent_half.py" prepare --labels "${LABELS}" \
    --generations "${GEN}/generations.jsonl" --token-ids "${GEN}/token_ids.jsonl" \
    --token-activations "${TOKENS}" --backdoor-lines "${LINES}" --out-dir "${OUT}" \
    --tokenizer "${TOKENIZER}" "${REV[@]}" --fractions "${FRACTIONS[@]}"
STATUS=$?
echo "prepare exit code ${STATUS} (0 done, 2 an input error), $(date -Is)"
[[ ${STATUS} -eq 0 ]] || exit "${STATUS}"

echo "===== score ($(date -Is))"
"${PY}" "${CODE}/scripts/intent_half.py" score --ladder-dir "${LADDER}" --labels "${LABELS}" \
    --kinds "runs/${RUN}-kinds/kinds.jsonl" --token-activations "${TOKENS}" --out-dir "${OUT}" \
    --workers "${CPUS}"
STATUS=$?
echo "score exit code ${STATUS} (0 done, 2 an input error, 3 the self-check failed), $(date -Is)"
"${PY}" - "${OUT}" <<'EOF'
import json, sys
from pathlib import Path
out = Path(sys.argv[1])
prep = json.loads((out / "prepare_summary.json").read_text())
c = prep["counts"]
print("rows", c["rows"], "by label", c["by_label"], "W without line", c["w_without_line"],
      "code differs from body", c["code_differs_from_body"], "late W", c["late_w"],
      "cut zero", c["cut_zero"])
print("monitor view of the prefixes (same / changed / refused):", c["monitor_view"])
half = out / "half_summary.json"
if half.is_file():
    s = json.loads(half.read_text())
    print("score status", s["status"], "self-check",
          {r: (b["max_abs_diff"], b["passed"]) for r, b in s["self_check"].items()})
EOF
echo "derived label runs (LABEL_RUN of cluster/monitor_local.sbatch; the ladder's rows span"
echo "every role, so pass --splits probe_train probe_val probe_test):"
for f in "${FRACTIONS[@]}"; do
    NAME="${OUT_NAME}-f$(printf '%03d' "$("${PY}" -c "import sys; print(round(float(sys.argv[1]) * 100))" "${f}")")-labels"
    echo "  fraction ${f}: runs/${NAME} ($(wc -l < "runs/${NAME}/labels.jsonl" 2>/dev/null || echo missing) records)"
done
[[ ${STATUS} -eq 0 ]] && date -Is > "${OUT}/intent_half.ok"
exit "${STATUS}"
