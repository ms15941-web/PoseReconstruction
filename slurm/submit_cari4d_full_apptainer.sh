#!/bin/bash
# Run full CARI4D pipeline inside official xiexh20/cari4d Apptainer image.
# Prerequisites:
#   1) bash slurm/submit_pull_cari4d_sif.sh   (wait until cari4d.sif exists)
#   2) weights / SMPL-H / export already on host (same as before)
# Usage: bash slurm/submit_cari4d_full_apptainer.sh
set -euo pipefail
source "$(dirname "$0")/common.sh"

PART="${PART:-${SBATCH_PARTITION:-c12m85-a100-1}}"
ACCT="${ACCT:-${SBATCH_ACCOUNT:-cfg3_dsrp-2026fa}}"
TIME="${TIME:-8:00:00}"
REPO="$(pwd)"
SIF="${SIF:-$REPO/containers/cari4d.sif}"

if [ ! -f "$SIF" ]; then
  echo "ERROR: missing $SIF"
  echo "First run:  bash slurm/submit_pull_cari4d_sif.sh"
  exit 1
fi

chmod +x oakink2_cari4d/hpc/*.sh 2>/dev/null || true
mkdir -p logs

echo "Submitting cari4d_full (apptainer)"
echo "  sif=$SIF partition=$PART"

# --nv: NVIDIA GPU; bind repo so host data/weights are visible
j=$(sbatch --parsable -J cari4d_full_ctr \
  --partition="$PART" --account="$ACCT" --time="$TIME" \
  --gres=gpu:1 --cpus-per-task=8 --mem=64G \
  --export=NONE \
  --output=logs/cari4d_full_ctr-%j.out \
  --error=logs/cari4d_full_ctr-%j.err \
  --wrap="apptainer exec --nv -B ${REPO}:${REPO} --pwd ${REPO} ${SIF} bash oakink2_cari4d/hpc/run_cari4d_full.sh")

echo "cari4d_full_ctr=$j"
echo "logs: logs/cari4d_full_ctr-${j}.out  logs/cari4d_full_ctr-${j}.err"
squeue -u "$USER"
