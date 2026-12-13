#!/bin/bash
# Run the test suite on a Linux CPU node, including the tests that need
# Linux resource limits and the dataset shards.
# Submit from ~/pcb:  cd ~/pcb && mkdir -p logs && sbatch code/repo/cluster/tests.sbatch
#
#SBATCH --job-name=pcb-test
#SBATCH --partition=normal
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --exclude=xcng0,xcng1
#SBATCH --output=logs/%x-%j.out

set -euo pipefail

PCB="${HOME}/pcb"
CODE="${PCB}/code/repo"
export PYTHONPATH="${CODE}/src"
export PCB_DATA_DIR="${PCB}/data/apps-control-arena"
export TMPDIR="${TMPDIR:-/tmp}"

echo "job ${SLURM_JOB_ID:-local} on $(hostname), commit $(cat "${CODE}/COMMIT"), $(date -Is)"
cd "${CODE}"
"${PCB}/venv/bin/python" -m pytest -q -p no:cacheprovider tests
