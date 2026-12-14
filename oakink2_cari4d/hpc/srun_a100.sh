#!/bin/bash
# From Torch LOGIN node: request 1x A100 and immediately run run_on_gpu.sh
set -euo pipefail

ACCOUNT="${ACCOUNT:-cfg3_dsrp-2026fa}"
PARTITION="${PARTITION:-c12m85-a100-1}"
TIME="${TIME:-4:00:00}"
CPUS="${CPUS:-8}"
MEM="${MEM:-64G}"
SCRATCH_ROOT="${SCRATCH_ROOT:-/scratch/$USER}"
REPO_DIR="${REPO_DIR:-$SCRATCH_ROOT/PoseReconstruction}"
SCRIPT="$REPO_DIR/oakink2_cari4d/hpc/run_on_gpu.sh"

# Ensure repo exists on shared scratch before srun (so the script path is valid)
if [ ! -f "$SCRIPT" ]; then
  mkdir -p "$SCRATCH_ROOT"
  if [ ! -d "$REPO_DIR/.git" ]; then
    git clone https://github.com/ms15941-web/PoseReconstruction.git "$REPO_DIR"
  else
    git -C "$REPO_DIR" pull --ff-only || true
  fi
fi
chmod +x "$SCRIPT" "$REPO_DIR/oakink2_cari4d/hpc/"*.sh

echo "Submitting interactive GPU job:"
echo "  account=$ACCOUNT partition=$PARTITION gres=gpu:1"
echo "  then: bash $SCRIPT"
echo

srun --account="$ACCOUNT" --partition="$PARTITION" --gres=gpu:1 \
  --cpus-per-task="$CPUS" --mem="$MEM" --time="$TIME" \
  bash "$SCRIPT" "$@"
