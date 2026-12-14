#!/bin/bash
# Run full CARI4D pipeline inside official Apptainer image (from Docker Hub).
# Prerequisites:
#   1) bash slurm/submit_pull_cari4d_sif.sh   # once
#   2) export already done; weights + SMPL-H in place under CARI4D/
set -euo pipefail
source "$(dirname "$0")/common.sh"

PART="${PART:-${SBATCH_PARTITION:-c12m85-a100-1}}"
ACCT="${ACCT:-${SBATCH_ACCOUNT:-cfg3_dsrp-2026fa}}"
TIME="${TIME:-8:00:00}"
CPUS="${CPUS:-8}"
MEM="${MEM:-64G}"
REPO="$(pwd)"
SIF="${SIF:-/scratch/$USER/containers/cari4d.sif}"

if [ ! -f "$SIF" ]; then
  echo "ERROR: missing $SIF"
  echo "  First: CPUS=4 bash slurm/submit_pull_cari4d_sif.sh"
  exit 1
fi

mkdir -p logs
chmod +x oakink2_cari4d/hpc/*.sh 2>/dev/null || true

echo "Submitting cari4d_full via Apptainer"
echo "  sif=$SIF"
echo "  repo=$REPO"

# --nv: pass host NVIDIA drivers into container
# bind repo so code/data/weights on scratch are visible at the same path
j=$(sbatch --parsable -J cari4d_full_sif \
  --partition="$PART" --account="$ACCT" --time="$TIME" \
  --gres=gpu:1 --cpus-per-task="$CPUS" --mem="$MEM" \
  --export=NONE \
  --output=logs/cari4d_full_sif-%j.out \
  --error=logs/cari4d_full_sif-%j.err \
  --wrap="apptainer exec --nv -B ${REPO}:${REPO} -B /scratch/${USER}:/scratch/${USER} ${SIF} bash -lc 'cd ${REPO} && bash oakink2_cari4d/hpc/run_cari4d_full.sh'")

echo "cari4d_full_sif=$j"
echo "logs: logs/cari4d_full_sif-${j}.out  logs/cari4d_full_sif-${j}.err"
squeue -u "$USER"
