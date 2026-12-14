#!/bin/bash
# One-shot CARI4D Python deps (official conda path).
# Run on a compute node with: conda activate cari4d
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$REPO_ROOT/CARI4D"

echo "Using python: $(which python)"
python -c "import sys; print(sys.version)"

pip install -U pip setuptools wheel

# chumpy often breaks isolated builds; install first without isolation
pip install "git+https://github.com/mattloper/chumpy@9b045ff5d6588a24a0bab52c83f032e2ba433e17" --no-build-isolation || \
  pip install chumpy --no-build-isolation || true

# Official bulk install (ignore already-satisfied / soft conflicts)
# Do NOT omit --no-build-isolation — that is what failed earlier.
pip install -r requirements.txt --no-build-isolation

# OakInk export extras (pin mediapipe for mp.solutions)
pip install h5py 'mediapipe>=0.10.9,<0.10.21' trimesh imageio imageio-ffmpeg

echo
echo "Smoke check:"
python - <<'PY'
mods = ["torch", "videoio", "einops", "omegaconf", "smplx", "trimesh", "h5py", "cv2"]
for m in mods:
    __import__(m)
    print("OK", m)
import torch
print("cuda", torch.cuda.is_available())
PY

echo "Deps install finished. Re-submit: bash slurm/submit_cari4d_full.sh"
