#!/bin/bash
# sbatch: pull xiexh20/cari4d Docker image to Apptainer SIF on Scratch.
set -euo pipefail
source "$(dirname "$0")/common.sh"

# Pull needs CPU/disk/network, NOT GPU. Default: n2c48m24 (name ≈ 48 CPU / ~24G mem).
PART="${PART:-${SBATCH_PARTITION:-n2c48m24}}"
ACCT="${ACCT:-${SBATCH_ACCOUNT:-cfg3_dsrp-2026fa}}"
TIME="${TIME:-4:00:00}"
# Stay under partition limits — m24 strongly suggests ~24G RAM max.
CPUS="${CPUS:-8}"
MEM="${MEM:-20G}"
NEED_GPU="${NEED_GPU:-0}"
REPO="$(pwd)"
OUT_DIR="${OUT_DIR:-/scratch/$USER/containers}"

mkdir -p logs
chmod +x oakink2_cari4d/hpc/*.sh 2>/dev/null || true

echo "Submitting cari4d_sif_pull"
echo "  partition=$PART account=$ACCT need_gpu=$NEED_GPU"
echo "  cpus=$CPUS mem=$MEM time=$TIME"
echo "  sif -> $OUT_DIR/cari4d.sif"

SBATCH_ARGS=(
  -J cari4d_sif
  --partition="$PART"
  --account="$ACCT"
  --time="$TIME"
  --cpus-per-task="$CPUS"
  --mem="$MEM"
  --export=NONE
  --output=logs/cari4d_sif-%j.out
  --error=logs/cari4d_sif-%j.err
)
if [ "$NEED_GPU" = "1" ]; then
  SBATCH_ARGS+=(--gres=gpu:1)
fi

j=$(sbatch --parsable "${SBATCH_ARGS[@]}" \
  --wrap="mkdir -p ${OUT_DIR}/cache ${OUT_DIR}/tmp && export SINGULARITY_CACHEDIR=${OUT_DIR}/cache SINGULARITY_TMPDIR=${OUT_DIR}/tmp APPTAINER_CACHEDIR=${OUT_DIR}/cache APPTAINER_TMPDIR=${OUT_DIR}/tmp && cd ${REPO} && OUT_DIR=${OUT_DIR} bash oakink2_cari4d/hpc/pull_cari4d_sif.sh")

echo "cari4d_sif=$j"
echo "logs: logs/cari4d_sif-${j}.out  logs/cari4d_sif-${j}.err"
squeue -u "$USER"
