#!/bin/bash
# One-shot payload for an A100 compute node.
# Usage (from login):
#   srun --account=cfg3_dsrp-2026fa --partition=c12m85-a100-1 --gres=gpu:1 \
#     --cpus-per-task=8 --mem=64G --time=4:00:00 \
#     bash /scratch/$USER/PoseReconstruction/oakink2_cari4d/hpc/run_on_gpu.sh
#
# Or after interactive srun:
#   bash oakink2_cari4d/hpc/run_on_gpu.sh
set -euo pipefail

########################################
# Config (override via env if needed)
########################################
ACCOUNT="${ACCOUNT:-cfg3_dsrp-2026fa}"
PARTITION="${PARTITION:-c12m85-a100-1}"
REPO_URL="${REPO_URL:-https://github.com/ms15941-web/PoseReconstruction.git}"
SCRATCH_ROOT="${SCRATCH_ROOT:-/scratch/$USER}"
REPO_DIR="${REPO_DIR:-$SCRATCH_ROOT/PoseReconstruction}"
ENV_NAME="${ENV_NAME:-cari4d}"
SEQ="${SEQ:-scene_01__A001++seq__d2192b41c9cddfd3f632__2023-04-27-18-43-22}"
MAX_FRAMES="${MAX_FRAMES:-120}"
STRIDE="${STRIDE:-3}"
FPS="${FPS:-12}"
SKIP_INSTALL="${SKIP_INSTALL:-0}"   # set 1 to skip pip if env already ready
STAGE="${STAGE:-oakink_gt}"         # oakink_gt | check_only

echo "============================================================"
echo "run_on_gpu.sh starting at $(date)"
echo "host=$(hostname)  user=$USER"
echo "REPO_DIR=$REPO_DIR  ENV_NAME=$ENV_NAME  STAGE=$STAGE"
echo "============================================================"

########################################
# 0) GPU check
########################################
if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "ERROR: nvidia-smi not found. Are you on a GPU node?"
  echo "Request one with:"
  echo "  srun --account=$ACCOUNT --partition=$PARTITION --gres=gpu:1 \\"
  echo "    --cpus-per-task=8 --mem=64G --time=4:00:00 --pty /bin/bash"
  exit 1
fi
nvidia-smi -L
nvidia-smi || true

########################################
# 1) Find / activate conda (miniconda or anaconda module)
########################################
activate_conda() {
  if [ -f "$HOME/miniconda3/etc/profile.d/conda.sh" ]; then
    # shellcheck disable=SC1091
    source "$HOME/miniconda3/etc/profile.d/conda.sh"
    return 0
  fi
  if [ -f "$SCRATCH_ROOT/miniconda3/etc/profile.d/conda.sh" ]; then
    # shellcheck disable=SC1091
    source "$SCRATCH_ROOT/miniconda3/etc/profile.d/conda.sh"
    return 0
  fi
  if [ -f "$HOME/mambaforge/etc/profile.d/conda.sh" ]; then
    # shellcheck disable=SC1091
    source "$HOME/mambaforge/etc/profile.d/conda.sh"
    return 0
  fi
  if command -v module >/dev/null 2>&1; then
    module purge || true
    module load anaconda3/2024.02 2>/dev/null || module load anaconda3 2>/dev/null || true
  fi
  if command -v conda >/dev/null 2>&1; then
    # shellcheck disable=SC1091
    source "$(conda info --base)/etc/profile.d/conda.sh"
    return 0
  fi
  return 1
}

if ! activate_conda; then
  echo "ERROR: cannot find conda/miniconda."
  echo "Install miniconda under \$HOME/miniconda3 or /scratch/\$USER/miniconda3 first."
  exit 1
fi
echo "conda base: $(conda info --base)"

########################################
# 2) Ensure env exists
########################################
if conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
  echo "Using existing env: $ENV_NAME"
else
  echo "Creating env: $ENV_NAME (python=3.10)"
  conda create -y -n "$ENV_NAME" python=3.10
fi
# shellcheck disable=SC1091
conda activate "$ENV_NAME"
echo "python: $(which python) ($(python -V 2>&1))"

########################################
# 3) Repo
########################################
mkdir -p "$SCRATCH_ROOT"
if [ ! -d "$REPO_DIR/.git" ]; then
  echo "Cloning $REPO_URL -> $REPO_DIR"
  git clone "$REPO_URL" "$REPO_DIR"
else
  echo "Updating repo at $REPO_DIR"
  git -C "$REPO_DIR" pull --ff-only || true
fi
cd "$REPO_DIR"

########################################
# 4) Install deps (once)
########################################
if [ "$SKIP_INSTALL" != "1" ]; then
  pip install --upgrade pip
  # CUDA torch wheel; fine if already installed
  pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
  pip install -r oakink2_cari4d/requirements-local.txt
fi

python - <<'PY'
import torch
print("torch", torch.__version__)
print("cuda_available", torch.cuda.is_available())
if torch.cuda.is_available():
    print("device", torch.cuda.get_device_name(0))
else:
    raise SystemExit("ERROR: torch does not see CUDA on this node")
PY

if [ "$STAGE" = "check_only" ]; then
  echo "STAGE=check_only done."
  exit 0
fi

########################################
# 5) OakInk sample -> GT pose videos
########################################
echo "Downloading OakInk sample + writing GT pose videos..."
python oakink2_cari4d/download_oakink2_sample.py --root data/oakink2
python oakink2_cari4d/prepare_oakink2_for_cari4d.py \
  --oakink2_root data/oakink2 \
  --seq "$SEQ" \
  --max_frames "$MAX_FRAMES" \
  --stride "$STRIDE" \
  --fps "$FPS"

GT_DIR="$REPO_DIR/data/cari4d-demo/oakink2/$SEQ/gt_pose"
echo
echo "============================================================"
echo "DONE at $(date)"
echo "GT videos:"
ls -lah "$GT_DIR"/*.mp4 2>/dev/null || true
echo
echo "Copy to laptop:"
echo "  scp $USER@login.torch.hpc.nyu.edu:'$GT_DIR/*.mp4' ~/Downloads/"
echo "============================================================"
echo
echo "Next (full CARI4D model) still needs weights + custom_video prep."
echo "Keep this env; we will add stage=cari4d later."
