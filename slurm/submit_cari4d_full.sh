#!/bin/bash
# Submit full CARI4D pipeline from OOD Jupyter (uses sbatch, not nested srun).
set -euo pipefail
source "$(dirname "$0")/common.sh"

PART="${PART:-${SBATCH_PARTITION:-c12m85-a100-1}}"
ACCT="${ACCT:-${SBATCH_ACCOUNT:-cfg3_dsrp-2026fa}}"
TIME="${TIME:-8:00:00}"

chmod +x oakink2_cari4d/hpc/*.sh 2>/dev/null || true
mkdir -p logs

# Prefer absolute wrap so --export=NONE still finds conda
CONDA_SH_DEFAULT="${CONDA_SH:-$HOME/miniconda3/etc/profile.d/conda.sh}"
CONDA_ENV_DEFAULT="${CONDA_ENV:-cari4d}"
REPO="$(pwd)"

echo "Submitting cari4d_full"
echo "  partition=$PART account=$ACCT time=$TIME"
echo "  repo=$REPO"

j=$(sbatch --parsable -J cari4d_full \
  --partition="$PART" --account="$ACCT" --time="$TIME" \
  --gres=gpu:1 --cpus-per-task=8 --mem=64G \
  --export=NONE \
  --output=logs/cari4d_full-%j.out \
  --error=logs/cari4d_full-%j.err \
  --wrap="source ${CONDA_SH_DEFAULT} && conda activate ${CONDA_ENV_DEFAULT} && cd ${REPO} && bash oakink2_cari4d/hpc/run_cari4d_full.sh")

echo "cari4d_full=$j"
echo "logs: logs/cari4d_full-${j}.out  logs/cari4d_full-${j}.err"
squeue -u "$USER"
