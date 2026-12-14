#!/bin/bash
# Generic single-GPU job (same pattern as parallel-refine):
#   sbatch slurm/run.sbatch <cmd> [args...]
#
# Partition/account: pass on CLI (--partition/--account) and/or via
# SBATCH_PARTITION / SBATCH_ACCOUNT from slurm/local.env.
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=4:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
set -euo pipefail

cd "${SLURM_SUBMIT_DIR}"

# Load local.env if present (PYTHON / CONDA_*)
if [ -f slurm/local.env ]; then
  # shellcheck disable=SC1091
  source slurm/local.env
fi

# Activate conda when PYTHON is not an absolute interpreter
if [ -n "${CONDA_SH:-}" ] && [ -f "${CONDA_SH}" ]; then
  # shellcheck disable=SC1090
  source "${CONDA_SH}"
  if [ -n "${CONDA_ENV:-}" ]; then
    conda activate "${CONDA_ENV}" || true
  fi
fi

echo "host=$(hostname) job=${SLURM_JOB_ID:-na} account=${SLURM_JOB_ACCOUNT:-na}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || nvidia-smi

# If first arg is a .py file, run with PYTHON; otherwise exec as a shell command.
if [ "$#" -ge 1 ] && [[ "$1" == *.py ]]; then
  "${PYTHON:-python}" "$@"
else
  "$@"
fi
