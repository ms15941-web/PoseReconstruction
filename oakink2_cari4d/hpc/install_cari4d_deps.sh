#!/bin/bash
# Phased / separate CARI4D dependency install (no bulk requirements.txt).
# Install only what the OakInk full pipeline needs, one group at a time.
#
# Usage:
#   conda activate cari4d
#   bash oakink2_cari4d/hpc/install_cari4d_deps.sh
# Or via GPU job:
#   bash slurm/submit_install_cari4d_deps.sh
#
# Resume: re-run anytime; already-installed packages are skipped by pip.
set -uo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$REPO_ROOT"
FAILS=()

# Needed before compiling nvdiffrast / pytorch3d / kaolin
# shellcheck disable=SC1091
source "$REPO_ROOT/oakink2_cari4d/hpc/setup_cuda_env.sh" || {
  echo "WARN: setup_cuda_env failed — PyPI steps may still work; CUDA ext builds will fail."
}

echo "============================================================"
echo "CARI4D phased deps (separate installs)"
echo "  python: $(which python)"
python -c "import sys; print('  version:', sys.version.split()[0])"
echo "  MAX_JOBS=${MAX_JOBS:-?}  TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST:-?}  CUDA_HOME=${CUDA_HOME:-unset}"
if python -c "import torch; raise SystemExit(0 if torch.cuda.is_available() else 1)" 2>/dev/null; then
  python -c "import torch; print('  GPU:', torch.cuda.get_device_name(0))"
else
  echo "  WARN: no CUDA — prefer: bash slurm/submit_install_cari4d_deps.sh"
fi
echo "============================================================"

step() {
  local title="$1"
  shift
  echo
  echo "======== $title ========"
  if "$@"; then
    echo "OK  $title"
  else
    echo "FAIL $title"
    FAILS+=("$title")
  fi
}

# --- 0) tooling ---
step "0 pip/setuptools/ninja" \
  pip install -U pip setuptools wheel ninja

# --- 1) light PyPI deps used across prep / export ---
step "1 core PyPI" \
  pip install \
    'numpy<2' \
    'opencv-python-headless>=4.8,<5' \
    'opencv-python>=4.8,<5' \
    scipy tqdm joblib pyyaml \
    h5py einops videoio==0.3.0 \
    omegaconf yacs \
    scikit-image scikit-learn \
    trimesh imageio imageio-ffmpeg \
    transformers accelerate \
    smplx timm roma \
    'mediapipe>=0.10.9,<0.10.21'

# --- 2) body models ---
step "2 chumpy (no isolation)" \
  pip install "git+https://github.com/mattloper/chumpy@9b045ff5d6588a24a0bab52c83f032e2ba433e17" --no-build-isolation

step "3 smplfitter" \
  pip install smplfitter --no-build-isolation

# --- 3) CUDA extensions (slow; one at a time) ---
step "4 nvdiffrast (compile, can take a while)" \
  pip install "git+https://github.com/NVlabs/nvdiffrast.git" --no-build-isolation

step "5 pytorch3d (compile, often 20-60+ min)" \
  pip install "git+https://github.com/facebookresearch/pytorch3d.git" --no-build-isolation

step "6 kaolin (compile; Dash skipped)" \
  env KAOLIN_SKIP_DASH_BUILD=1 FORCE_CUDA="${FORCE_CUDA:-1}" \
  pip install "git+https://github.com/NVIDIAGameWorks/kaolin.git" --no-build-isolation

# --- 4) optional extras some Utils / FP paths use ---
step "7 bps_torch + chamfer" \
  pip install \
    "git+https://github.com/otaheri/bps_torch@00fcac3dffd294211d4ea0363eaf6c2ca4e068dc" \
    "git+https://github.com/otaheri/chamfer_distance@f86f6f7cadd3aca642704573d1626c67ca2e2846" \
    --no-build-isolation

# --- smoke ---
echo
echo "======== smoke check ========"
python - <<'PY'
import importlib
needed = [
    "torch", "cv2", "numpy", "einops", "videoio", "omegaconf",
    "smplx", "trimesh", "h5py", "joblib", "skimage", "yacs", "mediapipe",
]
heavy = ["nvdiffrast", "pytorch3d", "kaolin", "chumpy", "smplfitter"]
bad = []
for m in needed + heavy:
    try:
        importlib.import_module(m if m != "nvdiffrast" else "nvdiffrast.torch")
        print("OK ", m)
    except Exception as e:
        print("MISS", m, "->", e)
        bad.append(m)
import torch
print("torch", torch.__version__, "cuda", torch.cuda.is_available())
raise SystemExit(1 if bad else 0)
PY
SMOKE=$?

echo
echo "============================================================"
if [ ${#FAILS[@]} -gt 0 ]; then
  echo "Failed steps: ${FAILS[*]}"
  echo "Re-run this script to retry; or install only the failed step manually."
fi
if [ "$SMOKE" -ne 0 ]; then
  echo "Smoke check FAILED — see MISS lines above."
  exit 1
fi
echo "All phased deps OK."
echo "Next: bash slurm/submit_cari4d_full.sh"
echo "============================================================"
exit 0
