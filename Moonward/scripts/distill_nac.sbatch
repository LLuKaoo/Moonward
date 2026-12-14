#!/usr/bin/env bash
#SBATCH --job-name=moonward_nac_distill
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=16
#SBATCH --output=moonward-nac-%j.out
#SBATCH --error=moonward-nac-%j.err
set -euo pipefail
# Activate the environment and submit from the repository root or model directory.
MODEL_DIR="${SLURM_SUBMIT_DIR:?Submit from the repository root or model directory}"
if [[ -f "${MODEL_DIR}/Moonward/scripts/distill_nac.sh" ]]; then
  MODEL_DIR="${MODEL_DIR}/Moonward"
fi
if [[ ! -f "${MODEL_DIR}/scripts/distill_nac.sh" ]]; then
  printf 'Submit from the Moonward repository root or its model directory.\n' >&2
  exit 1
fi
cd "${MODEL_DIR}"
export NUM_GPUS="${NUM_GPUS:-8}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
exec bash scripts/distill_nac.sh "$@"
