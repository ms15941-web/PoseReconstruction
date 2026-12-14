#!/bin/bash
# Run ON a GPU compute node (after srun), not on login.
# Creates /scratch/$USER/envs/cari4d and installs torch + oakink prep deps.
set -euo pipefail

ENV_PREFIX="${ENV_PREFIX:-/scratch/$USER/envs/cari4d}"
REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"

echo "== hostname =="; hostname
echo "== GPU =="; nvidia-smi -L || { echo "ERROR: no GPU. Did you srun onto a GPU node?"; exit 1; }

module purge
module load anaconda3/2024.02

mkdir -p "/scratch/$USER/conda_pkgs" "$HOME/.conda" "$(dirname "$ENV_PREFIX")"
if [ -e "$HOME/.conda/pkgs" ] && [ ! -L "$HOME/.conda/pkgs" ]; then
  mv "$HOME/.conda/pkgs" "$HOME/.conda/pkgs.bak.$(date +%s)"
fi
ln -sfn "/scratch/$USER/conda_pkgs" "$HOME/.conda/pkgs"

if [ ! -d "$ENV_PREFIX" ]; then
  echo "Creating conda env at $ENV_PREFIX"
  conda create -y -p "$ENV_PREFIX" python=3.10
else
  echo "Env exists: $ENV_PREFIX"
fi

# shellcheck disable=SC1091
source activate "$ENV_PREFIX"
python -V
pip install --upgrade pip
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
pip install -r "$REPO_ROOT/oakink2_cari4d/requirements-local.txt"

python - <<'PY'
import torch
print("torch", torch.__version__)
print("cuda", torch.cuda.is_available())
if torch.cuda.is_available():
    print("device", torch.cuda.get_device_name(0))
PY

echo
echo "DONE. Next time activate with:"
echo "  module load anaconda3/2024.02 && source activate $ENV_PREFIX"
echo "Then run stage 2 (OakInk download + GT video)."
