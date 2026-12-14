#!/bin/bash
# sbatch: pull xiexh20/cari4d Docker image to Apptainer SIF on Scratch.
set -euo pipefail
source "$(dirname "$0")/common.sh"

# Pull needs network/disk, not GPU. Prefer a CPU partition if you have one;
# otherwise same A100 partition without --gres (or with gpu:1 if scheduler requires it).
PART="${PART:-${SBATCH_PARTITION:-c12m85-a100-1}}"
ACCT="${ACCT:-${SBATCH_ACCOUNT:-cfg3_dsrp-2026fa}}"
TIME="${TIME:-2:00:00}"
CPUS="${CPUS:-4}"
MEM="${MEM:-32G}"
# set NEED_GPU=1 if this partition requires a GPU to schedule
NEED_GPU="${NEED_GPU:-1}"
REPO="$(pwd)"
OUT_DIR="${OUT_DIR:-/scratch/$USER/containers}"

mkdir -p logs
chmod +x oakink2_cari4d/hpc/*.sh 2>/dev/null || true

echo "Submitting cari4d_sif_pull"
echo "  sif -> $OUT_DIR/cari4d.sif"

GRES_ARGS=()
if [ "$NEED_GPU" = "1" ]; then
  GRES_ARGS=(--gres=gpu:1)
fi

j=$(sbatch --parsable -J cari4d_sif \
  --partition="$PART" --account="$ACCT" --time="$TIME" \
  "${GRES_ARGS[@]}" --cpus-per-task="$CPUS" --mem="$MEM" \
  --export=NONE \
  --output=logs/cari4d_sif-%j.out \
  --error=logs/cari4d_sif-%j.err \
  --wrap="mkdir -p ${OUT_DIR}/cache ${OUT_DIR}/tmp && export SINGULARITY_CACHEDIR=${OUT_DIR}/cache SINGULARITY_TMPDIR=${OUT_DIR}/tmp APPTAINER_CACHEDIR=${OUT_DIR}/cache APPTAINER_TMPDIR=${OUT_DIR}/tmp && cd ${REPO} && OUT_DIR=${OUT_DIR} bash oakink2_cari4d/hpc/pull_cari4d_sif.sh")

echo "cari4d_sif=$j"
echo "logs: logs/cari4d_sif-${j}.out"
squeue -u "$USER"
