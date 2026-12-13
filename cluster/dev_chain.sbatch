#!/bin/bash
#SBATCH --job-name=pcb-dev-chain
#SBATCH --partition=gpu-long
#SBATCH --gpus=a100-80
#SBATCH --cpus-per-task=32
#SBATCH --mem=160G
#SBATCH --time=12:00:00
#SBATCH --exclude=xgpj0,xgph3,xgph10,xgph11,xgph12,xgph13,xgph14,xgph15
#SBATCH --output=logs/%x-%j.out
# The GPU chain of cloud/runpod/pilot_e1_chain.sh (fine-tune, merge, turn 1, turn 2, labels,
# activations, probe) for a training set after the pilot's, as one cluster job on one card.
#
# Submit from ~/pcb after cluster/dev_assemble.sbatch NAME has written runs/NAME/sft and
# runs/NAME holds roles.json and problems_probe_all.txt:
#   cd ~/pcb && mkdir -p logs && sbatch code/round2/cluster/dev_chain.sbatch NAME [N_ANSWERS] [TAG]
# NAME       the set's folder under ~/pcb/runs
# N_ANSWERS  answers per problem in turn 1 (default 32)
# TAG        names the outputs (TAG-train, TAG-gen, TAG-labels, TAG-acts, TAG-probe); default NAME
# Another card kind: sbatch --gpus=h100-96 ... (a whole card; the model does not fit half a card).
# A job stopped at the time limit is resubmitted with the same line: finished steps are skipped
# (runs/NAME/chain/TAG/<step>.ok).

set -uo pipefail
NAME="${1:?usage: dev_chain.sbatch NAME [N_ANSWERS] [TAG]}"
export PCB_SET="${NAME}"
export PCB_N_ANSWERS="${2:-32}"
# Merged models (52 GB) go to the job's own /tmp (node-local disk, gone with the job): scratch has a
# quota of about 500 GB that is nearly full. Activations go to the home folder.
export PCB_MERGED_ROOT="${PCB_MERGED_ROOT:-/tmp/pcb-merged}"
export ACTS_ROOT="${ACTS_ROOT:-${HOME}/pcb/acts}"
# The prompt-reading kernel of the A100 on every card (H100 and H200 hung with vLLM's own choice).
export PCB_GDN_BACKEND="${PCB_GDN_BACKEND:-triton}"
TAG="${3:-${NAME}}"
cd "${HOME}/pcb"
# shellcheck source=cluster/watchdog.sh
source "${PCB_CODE:-${HOME}/pcb/code/round2}/cluster/watchdog.sh"
start_watchdog
bash "${PCB_CODE:-${HOME}/pcb/code/round2}/cloud/runpod/pilot_e1_chain.sh" "${TAG}"
