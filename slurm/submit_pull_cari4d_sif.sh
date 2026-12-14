#!/bin/bash
# Pull official CARI4D Docker image -> Apptainer .sif on a compute node.
# Usage: bash slurm/submit_pull_cari4d_sif.sh
set -euo pipefail
source "$(dirname "$0")/common.sh"

PART="${PART:-${SBATCH_PARTITION:-c12m85-a100-1}}"
# Pull is network/CPU heavy; GPU partition OK but interactive CPU also fine if available
ACCT="${ACCT:-${SBATCH_ACCOUNT:-cfg3_dsrp-2026fa}}"
TIME="${TIME:-2:00:00}"
REPO="$(pwd)"
IMG_DIR="${IMG_DIR:-$REPO/containers}"
SIF="${SIF:-$IMG_DIR/cari4d.sif}"
CACHE="${APPTAINER_CACHEDIR:-$REPO/containers/apptainer_cache}"

mkdir -p logs "$IMG_DIR" "$CACHE"

echo "Submitting cari4d_sif_pull"
echo "  sif=$SIF"
echo "  cache=$CACHE"

# Request 1 GPU so the job is accepted on c12m85-a100-1 (pull itself is CPU/network).
j=$(sbatch --parsable -J cari4d_sif \
  --partition="$PART" --account="$ACCT" --time="$TIME" \
  --gres=gpu:1 --cpus-per-task=4 --mem=32G \
  --export=NONE \
  --output=logs/cari4d_sif-%j.out \
  --error=logs/cari4d_sif-%j.err \
  --wrap="export APPTAINER_CACHEDIR=${CACHE} APPTAINER_TMPDIR=${CACHE}/tmp && mkdir -p \"\$APPTAINER_CACHEDIR\" \"\$APPTAINER_TMPDIR\" && cd ${IMG_DIR} && apptainer pull --force ${SIF} docker://xiexh20/cari4d:latest && ls -lh ${SIF}")

echo "cari4d_sif=$j"
echo "logs: logs/cari4d_sif-${j}.out"
squeue -u "$USER"
