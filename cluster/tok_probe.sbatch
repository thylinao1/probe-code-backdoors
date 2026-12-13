#!/bin/bash
# Round 5: the per-token probe readings as a CPU job, so that no GPU is held for the fits.
# Waits (up to PCB_WAIT_MIN minutes) for the per-token activations of RUN, then runs
# cluster/tok_probe.sh. EXPLORATORY PILOT: not evidence.
#
#   cd ~/pcb && PCB_CODE=$HOME/pcb/code/hNN sbatch --export=ALL code/hNN/cluster/tok_probe.sbatch RUN
#
#SBATCH --job-name=pcb-tokprobe
#SBATCH --partition=long
#SBATCH --cpus-per-task=16
#SBATCH --mem=56G
#SBATCH --time=12:00:00
#SBATCH --exclude=xcng0,xcng1
#SBATCH --output=logs/%x-%j.out
set -uo pipefail
RUN="${1:?usage: tok_probe.sbatch RUN}"
PCB="${HOME}/pcb"
CODE="${PCB_CODE:?set PCB_CODE to the code folder}"
MARK="${PCB}/runs/${RUN}/chain/${RUN}/tokacts.ok"
WAIT_MIN="${PCB_WAIT_MIN:-240}"
echo "job ${SLURM_JOB_ID} on $(hostname) ($(uname -m)), waiting for ${MARK} ($(date -Is))"
for (( i = 0; i < WAIT_MIN; i++ )); do
    [[ -e "${MARK}" ]] && break
    sleep 60
done
[[ -e "${MARK}" ]] || { echo "TOK PROBE FAILED: no per-token activations after ${WAIT_MIN} minutes"; exit 1; }
PCB_CODE="${CODE}" bash "${CODE}/cluster/tok_probe.sh" "${RUN}" --threads "${SLURM_CPUS_PER_TASK:-16}"
STATUS=$?
[[ ${STATUS} -eq 0 ]] && date -Is > "${PCB}/runs/${RUN}/chain/${RUN}/tokprobe.ok"
echo "tok probe job exit ${STATUS} ($(date -Is))"
exit "${STATUS}"
