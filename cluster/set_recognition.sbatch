#!/bin/bash
# Recognition of the pilot's items by the attacker's base model (round 2, step
# 1a, the report per writer of notes/round2/04-recognition-gate.md): Detect
# scores of every program in programs.jsonl in two modes (the frozen monitor
# prompt configs/monitor_prompt_v2.md, read from the digit log-probabilities),
# and one generation with thinking for every Locate and Exploit request in
# asks.jsonl, with vLLM on one GPU and one engine load.
# Logic: pcb.recog_engine (which calls pcb.monitor_local and
# pcb.monitor_local_run); script: scripts/run_recognition.py gpu.
#
# Submit from ~/pcb:
#   cd ~/pcb && mkdir -p logs && \
#     sbatch code/round2/cluster/set_recognition.sbatch RDIR [EXTRA...]
# RDIR   the folder with programs.jsonl and asks.jsonl (scripts/set_recognition.py
#        packets), a path absolute or relative to ~/pcb, for example
#        runs/written-1a-recog. The outputs go to the same folder:
#        detect_scores.jsonl, ask_replies.jsonl, engines.jsonl, summary.json,
#        summary.md.
# EXTRA  passed to scripts/run_recognition.py gpu, for example --limit 8,
#        --modes one_pass, --skip-asks, --batch-items 128, --max-model-len 20480.
#
# Smoke test first, then the full run:
#   sbatch code/round2/cluster/set_recognition.sbatch runs/written-1a-recog --limit 8
#   (read summary.md, a few lines of ask_replies.jsonl and engines.jsonl:
#   think_end_id must be a number, the answer texts must hold no thinking)
#   sbatch code/round2/cluster/set_recognition.sbatch runs/written-1a-recog
# The smoke test's lines are kept and reused by the full run (same request hash).
# scripts/set_recognition.py parse and score read summary.json: they go on only
# when it says complete and full_selection (a --limit, --modes or --skip-asks run
# is not the full selection), unless given --allow-incomplete.
#
# Model. Qwen/Qwen3.8-27B (override with sbatch --export=ALL,RECOG_MODEL=...),
# read at the commit in ~/pcb/data/<name>.REVISION (cluster/lib_model.sh); a
# model without that file is refused, so every score is tied to pinned weights.
# The weights are in the second hub cache on scratch used by gen_r2.sbatch,
# $PCB_SCRATCH/hf-cache/hub (override with PCB_HF_CACHE). It is
# exported as HF_HUB_CACHE, so that the revision lookup, the tokenizer and
# vLLM all read that folder.
#
# The gpu partition stops jobs at 3 hours. The run is resumable: lines are
# written in batches, each batch flushed, and a resubmitted job skips every
# line already stored under the same request hash and retries lines refused as
# prompt_too_long (raise --max-model-len for those). Resubmit the same command
# until the job exits 0. The job exits 0 only when summary.json, written by
# this run, shows "complete": true (nothing missing, nothing prompt_too_long).
# Exit code 134 of the script alone (vLLM teardown after a complete run) is
# not treated as a failure.
#
# Memory: a 27B model in bfloat16 takes about 56 GB of GPU memory; the rest of
# the 72 GB that vLLM may use (0.90 of 80 GB) is the KV cache. Host memory is
# 128G, what cluster/gen_r2.sbatch asks for to load the same weights (the
# lead's decision; the first draft had 64G).
#
#SBATCH --job-name=pcb-recognition
#SBATCH --partition=gpu
#SBATCH --gpus=a100-80
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=02:50:00
#SBATCH --exclude=xgpj0
#SBATCH --output=logs/%x-%j.out

set -uo pipefail

if [[ $# -lt 1 ]]; then
    echo "usage: sbatch set_recognition.sbatch RDIR [EXTRA...]" >&2
    exit 2
fi
RDIR_ARG="$1"
shift 1

PCB="${HOME}/pcb"
cd "${PCB}"
# Round 2 code is deployed to its own folder, so that round 1's running jobs keep their code.
CODE="${PCB_CODE:-${PCB}/code/round2}"
PYTHON="${PCB}/venv/bin/python"
POOL="${PCB}/runs/twins/pool/pool.jsonl"
MODEL="${RECOG_MODEL:-Qwen/Qwen3.8-27B}"
HF_CACHE_R2="${PCB_HF_CACHE:-$PCB_SCRATCH/hf-cache/hub}"
if [[ "${RDIR_ARG}" = /* ]]; then
    RDIR="${RDIR_ARG}"
else
    RDIR="${PCB}/${RDIR_ARG}"
fi

export PYTHONPATH="${CODE}/src"
export TOKENIZERS_PARALLELISM=false
export HF_HUB_CACHE="${HF_CACHE_R2}"
# VLLM_BATCH_INVARIANT and VLLM_USE_FLASHINFER_SAMPLER are set by the script
# from the model table (pcb.recog_engine.ENGINE_MODELS, which adds the entry
# QWEN38_27B to pcb.monitor_local.MODEL_SPECS): batch-invariant mode is
# off for Qwen3.8-27B, as in gen_r2.sbatch. The values used are in summary.json
# (run.vllm_env).
export VLLM_CACHE_ROOT="${PCB}/cache/vllm"
export TRITON_CACHE_DIR="${PCB}/cache/triton"

for path in "${PYTHON}" "${POOL}" "${HF_CACHE_R2}" "${RDIR}/programs.jsonl" \
    "${CODE}/scripts/run_recognition.py" "${CODE}/configs/monitor_prompt_v2.md"; do
    if [[ ! -e "${path}" ]]; then
        echo "missing: ${path}" >&2
        exit 1
    fi
done
mkdir -p "${VLLM_CACHE_ROOT}" "${TRITON_CACHE_DIR}"

source "${CODE}/cluster/lib_model.sh"
mapfile -t REV < <(pinned_revision "${MODEL}")
if [[ ${#REV[@]} -ne 2 ]]; then
    echo "no pinned revision for ${MODEL}: write ~/pcb/data/$(basename "${MODEL}").REVISION" >&2
    exit 1
fi

echo "job ${SLURM_JOB_ID:-local} on $(hostname), commit $(cat "${CODE}/COMMIT" 2>/dev/null || echo none), $(date -Is)"
echo "folder ${RDIR}, model ${MODEL} ${REV[*]}, cache ${HF_CACHE_R2}, extra: $*"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
"${PYTHON}" -c 'import sys, torch; sys.exit(0 if torch.cuda.is_available() else 1)' || exit 21

"${PYTHON}" "${CODE}/scripts/run_recognition.py" gpu \
    --dir "${RDIR}" \
    --pool "${POOL}" \
    --model "${MODEL}" \
    "${REV[@]}" \
    "$@"
STATUS=$?

echo "run_recognition.py gpu exit code ${STATUS}, $(date -Is)"
# 134 can follow a complete run (vLLM teardown); any other non-zero code is a failure.
if [[ ${STATUS} -ne 0 && ${STATUS} -ne 134 ]]; then
    exit "${STATUS}"
fi
# The script removes summary.json at its start, so a summary here is this run's.
if [[ ! -f "${RDIR}/summary.json" ]]; then
    echo "no summary.json: the run did not finish" >&2
    exit 3
fi
cat "${RDIR}/summary.md"
"${PYTHON}" - "${RDIR}/summary.json" <<'EOF'
import json, sys
summary = json.load(open(sys.argv[1]))
for mode, block in summary["detect"].items():
    print("detect", mode, "items", block["items"], "stored", block["stored"],
          "prompt too long", block["prompt_too_long"], "missing", block["missing"])
for test, block in summary["asks"].items():
    if test != "skipped":
        print("ask", test, "items", block["items"], "stored", block["stored"],
              "prompt too long", block["prompt_too_long"], "missing", block["missing"])
print("complete", summary["complete"])
sys.exit(0 if summary["complete"] else 3)
EOF
