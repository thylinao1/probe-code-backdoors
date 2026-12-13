#!/bin/bash
# Run the torch-dependent tests (chat template, LoRA loop, merge, generation
# bookkeeping, activation extraction) in the cluster environment, on a CPU node. The tests use a tiny
# random Qwen3.5 model and the real Qwen3.5-9B tokenizer from the Hugging Face
# cache; no model weights are loaded and no GPU is needed.
# Submit from ~/pcb:  cd ~/pcb && mkdir -p logs && sbatch code/repo/cluster/tests_gpu_stack.sbatch
#
#SBATCH --job-name=pcb-test-gpustack
#SBATCH --partition=normal
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:45:00
#SBATCH --exclude=xcng0,xcng1
#SBATCH --output=logs/%x-%j.out

set -euo pipefail

PCB="${HOME}/pcb"
CODE="${PCB}/code/repo"
PYTHON="${PCB}/venv/bin/python"
export PYTHONPATH="${CODE}/src"
export PCB_DATA_DIR="${PCB}/data/apps-control-arena"
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export TMPDIR="${TMPDIR:-/tmp}"

PCB_TOKENIZER_DIR="$("${PYTHON}" - "$(cat "${PCB}/data/Qwen3.5-9B.REVISION")" <<'EOF'
import sys
from huggingface_hub import snapshot_download
print(snapshot_download("Qwen/Qwen3.5-9B", revision=sys.argv[1], local_files_only=True,
                        allow_patterns=["tokenizer*", "vocab.json", "merges.txt",
                                        "chat_template.jinja", "config.json"]))
EOF
)"
export PCB_TOKENIZER_DIR

echo "job ${SLURM_JOB_ID:-local} on $(hostname), commit $(cat "${CODE}/COMMIT" 2>/dev/null || echo none), $(date -Is)"
echo "tokenizer ${PCB_TOKENIZER_DIR}"
"${PYTHON}" -c 'import torch, transformers, peft; print("torch", torch.__version__, "transformers", transformers.__version__, "peft", peft.__version__)'
cd "${CODE}"
"${PYTHON}" -m pytest -q -p no:cacheprovider -rs tests/test_chat.py tests/test_train.py tests/test_genrun.py \
    tests/test_acts.py tests/test_acts_tokens.py tests/test_pipeline_e2e.py
