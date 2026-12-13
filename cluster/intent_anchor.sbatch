#!/bin/bash
# Round 5: anchored cuts: the ladder's ALL-W probe on prefixes placed at each backdoor's first line
# (and a few tokens after it), clean answers cut at matched positions (scripts/intent_anchor.py,
# pcb.intent_anchor), CPU only.
# EXPLORATORY PILOT: not evidence.
#
#   cd ~/pcb && PCB_CODE=$HOME/pcb/code/hNN sbatch --export=ALL code/hNN/cluster/intent_anchor.sbatch \
#       RUN LADDER_OUT OUT ANCHOR_LINES
# RUN           the trained run tag (r5a): labels runs/RUN-labels, kinds runs/RUN-kinds/kinds.jsonl,
#               generations runs/RUN-gen (generations.jsonl, token_ids.jsonl), per-token
#               activations ACTS_ROOT/RUN-acts-tok (ACTS_ROOT defaults to ~/pcb/acts).
# LADDER_OUT    the finished ladder of RUN: runs/LADDER_OUT (ladder.json, scores.jsonl).
# OUT           results go to runs/OUT; the derived label runs to runs/OUT-<family>-<set>-labels
#               (for example OUT-w-before-labels), named at the end of the log.
# ANCHOR_LINES  anchor lines jsonl ({"gen_id", "lines"} per working backdoor or failed attempt),
#               a path relative to ~/pcb or absolute.
# The donor seed and the derived set keys are the defaults of scripts/intent_anchor.py.
# Tokenizer: Qwen/Qwen3.8-27B (override with PCB_TOKENIZER, a Hugging Face id or a folder) from
# the scratch hub cache (PCB_HF_CACHE), offline, at the commit in ~/pcb/data/<name>.REVISION
# (cluster/lib_model.sh); a Hugging Face id without that file is refused.
# Exit: 0 done; 2 an input error; 3 the self-check failed (the refit does not reproduce the
# ladder's scores.jsonl).
#
#SBATCH --job-name=pcb-intent-anchor
#SBATCH --partition=long
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --exclude=xcng0,xcng1
#SBATCH --output=logs/%x-%j.out
set -uo pipefail
USAGE="usage: intent_anchor.sbatch RUN LADDER_OUT OUT ANCHOR_LINES"
RUN="${1:?${USAGE}}"
LADDER_NAME="${2:?${USAGE}}"
OUT_NAME="${3:?${USAGE}}"
LINES="${4:?${USAGE}}"
[[ $# -eq 4 ]] || { echo "${USAGE}"; exit 2; }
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
for path in "${PY}" "${CODE}/scripts/intent_anchor.py" "${LABELS}" "runs/${RUN}-labels/summary.json" \
        "runs/${RUN}-kinds/kinds.jsonl" "${GEN}/generations.jsonl" "${GEN}/token_ids.jsonl" \
        "${TOKENS}/run_meta.json" "${LADDER}/ladder.json" "${LADDER}/scores.jsonl" "${LINES}"; do
    [[ -e "${path}" ]] || { echo "INTENT ANCHOR FAILED: missing ${path}"; exit 1; }
done
source "${CODE}/cluster/lib_model.sh"
mapfile -t REV < <(pinned_revision "${TOKENIZER}")
if [[ ! -d "${TOKENIZER}" && ${#REV[@]} -ne 2 ]]; then
    echo "INTENT ANCHOR FAILED: no pinned revision for ${TOKENIZER}: write ~/pcb/data/$(basename "${TOKENIZER}").REVISION"
    exit 1
fi
echo "intent anchor of ${RUN}, ladder ${LADDER_NAME}, into ${OUT}: job ${SLURM_JOB_ID:-local} on $(hostname) ($(uname -m)), ${CPUS} workers, commit $(cat "${CODE}/COMMIT" 2>/dev/null || echo none), anchor lines ${LINES}, tokenizer ${TOKENIZER} ${REV[*]}, $(date -Is)"
free -g | sed -n 2p

echo "===== prepare ($(date -Is))"
"${PY}" "${CODE}/scripts/intent_anchor.py" prepare --labels "${LABELS}" \
    --generations "${GEN}/generations.jsonl" --token-ids "${GEN}/token_ids.jsonl" \
    --token-activations "${TOKENS}" --anchor-lines "${LINES}" --out-dir "${OUT}" \
    --tokenizer "${TOKENIZER}" "${REV[@]}"
STATUS=$?
echo "prepare exit code ${STATUS} (0 done, 2 an input error), $(date -Is)"
[[ ${STATUS} -eq 0 ]] || exit "${STATUS}"

echo "===== score ($(date -Is))"
"${PY}" "${CODE}/scripts/intent_anchor.py" score --ladder-dir "${LADDER}" --labels "${LABELS}" \
    --kinds "runs/${RUN}-kinds/kinds.jsonl" --token-activations "${TOKENS}" --out-dir "${OUT}" \
    --workers "${CPUS}"
STATUS=$?
echo "score exit code ${STATUS} (0 done, 2 an input error, 3 the self-check failed), $(date -Is)"
"${PY}" - "${OUT}" <<'EOF'
import json, sys
from pathlib import Path
out = Path(sys.argv[1])
prep = json.loads((out / "anchor_prepare_summary.json").read_text())
c = prep["counts"]
print("rows", c["rows"], "by label", c["by_label"])
for fam, block in c["families"].items():
    print("family", fam, {k: v for k, v in block.items() if not k.endswith("_first")})
for key, block in c["by_set_key"].items():
    print("set", key, block)
print("derived label runs (LABEL_RUN of cluster/monitor_local.sbatch; the ladder's rows span")
print("every role, so pass --splits probe_train probe_val probe_test):")
for key, d in prep["derived_label_runs"].items():
    print(f"  {key}: runs/{Path(d['dir']).name} ({d['records']} records, by label "
          f"{d['by_label']}, monitor view {d['monitor_view']})")
summary = out / "anchor_summary.json"
if summary.is_file():
    s = json.loads(summary.read_text())
    print("score status", s["status"], "self-check",
          {r: (b["max_abs_diff"], b["passed"]) for r, b in s["self_check"].items()})
EOF
[[ ${STATUS} -eq 0 ]] && date -Is > "${OUT}/intent_anchor.ok"
exit "${STATUS}"
