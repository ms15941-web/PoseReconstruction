#!/bin/bash
# Mirror of your NLP submit style:
#   source slurm/local.env
#   sbatch --partition=$PART --account=$ACCT slurm/run.sbatch <work>
#
# From repo root on Torch login:
#   bash slurm/submit_oakink_gt.sh
set -euo pipefail
source "$(dirname "$0")/common.sh"

PART="${PART:-${SBATCH_PARTITION:-c12m85-a100-1}}"
ACCT="${ACCT:-${SBATCH_ACCOUNT:-cfg3_dsrp-2026fa}}"

# Make sure helper scripts are executable
chmod +x oakink2_cari4d/hpc/*.sh 2>/dev/null || true

echo "Submitting OakInk GT stage"
echo "  partition=$PART account=$ACCT"

j=$(sbatch --parsable -J oakink_gt \
  --partition="$PART" --account="$ACCT" --time=4:00:00 \
  slurm/run.sbatch bash oakink2_cari4d/hpc/run_on_gpu.sh)

echo "oakink_gt=$j"
echo "logs: logs/oakink_gt-${j}.out  logs/oakink_gt-${j}.err"
squeue -u "$USER"
