#!/bin/bash
# One-shot CARI4D deps for NYU Torch HPC.
# Handles known failure modes up front (chumpy isolation, kaolin/node, mediapipe API).
#
# Usage (compute node, GPU preferred):
#   conda activate cari4d
#   bash oakink2_cari4d/hpc/install_cari4d_deps.sh
set -uo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$REPO_ROOT/CARI4D"
REQ="$REPO_ROOT/CARI4D/requirements.txt"
TMP_REQ="$(mktemp)"
FAILS=()

echo "============================================================"
echo "CARI4D deps install"
echo "  python: $(which python)"
python -c "import sys; print('  version:', sys.version.split()[0])"
echo "============================================================"

# --- env flags that prevent the errors you already hit ---
export KAOLIN_SKIP_DASH_BUILD=1          # no Node.js / Dash UI needed for inference
export FORCE_CUDA="${FORCE_CUDA:-}"
# Parallel C++/CUDA compile (set by sbatch submit, or default here)
export MAX_JOBS="${MAX_JOBS:-8}"
export CMAKE_BUILD_PARALLEL_LEVEL="${CMAKE_BUILD_PARALLEL_LEVEL:-$MAX_JOBS}"
# A100 only — skip compiling for every GPU arch (huge speedup)
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-8.0}"

echo "  MAX_JOBS=$MAX_JOBS  TORCH_CUDA_ARCH_LIST=$TORCH_CUDA_ARCH_LIST"
echo "  KAOLIN_SKIP_DASH_BUILD=$KAOLIN_SKIP_DASH_BUILD"

if python -c "import torch; raise SystemExit(0 if torch.cuda.is_available() else 1)" 2>/dev/null; then
  export FORCE_CUDA=1
  python -c "import torch; print('  GPU:', torch.cuda.get_device_name(0))"
else
  echo "  WARN: torch.cuda not available — kaolin/pytorch3d may build CPU-only."
  echo "  Prefer: bash slurm/submit_install_cari4d_deps.sh"
fi

pip install -U pip setuptools wheel ninja

# --- 1) PyPI-only slice of requirements (drop every git+ line) ---
# Official file mixes hundreds of pins + several source builds; git lines are
# installed separately with the right flags so one failure does not abort all.
grep -vE '^\s*(#|$)' "$REQ" | grep -v 'git+' > "$TMP_REQ" || true
# chumpy is listed as "chumpy @ git+..." — already dropped; install below.
# Also drop xformers if it fights the torch build; reinstall soft later.
grep -viE '^xformers' "$TMP_REQ" > "${TMP_REQ}.2" && mv "${TMP_REQ}.2" "$TMP_REQ"

echo
echo "[1/3] Installing PyPI requirements (no git builds) ..."
if ! pip install -r "$TMP_REQ" --no-build-isolation; then
  echo "WARN: bulk PyPI install reported errors; continuing with targeted packages."
  FAILS+=("requirements-pypi-partial")
fi
rm -f "$TMP_REQ"

# Align OpenCV / numpy with mediapipe classic API
pip install 'numpy<2' 'opencv-python-headless>=4.8,<5' 'opencv-python>=4.8,<5' \
  'mediapipe>=0.10.9,<0.10.21' h5py trimesh imageio imageio-ffmpeg einops videoio==0.3.0 \
  omegaconf joblib scikit-image yacs smplx timm roma || FAILS+=("core-pins")

# --- 2) Awkward source packages, one by one, with workarounds ---
echo
echo "[2/3] Installing source / special packages ..."

install_one() {
  local name="$1"
  shift
  echo "---- $name ----"
  if "$@"; then
    echo "OK  $name"
  else
    echo "FAIL $name"
    FAILS+=("$name")
  fi
}

install_one chumpy \
  pip install "git+https://github.com/mattloper/chumpy@9b045ff5d6588a24a0bab52c83f032e2ba433e17" --no-build-isolation

install_one bps_torch \
  pip install "git+https://github.com/otaheri/bps_torch@00fcac3dffd294211d4ea0363eaf6c2ca4e068dc" --no-build-isolation

install_one chamfer_distance \
  pip install "git+https://github.com/otaheri/chamfer_distance@f86f6f7cadd3aca642704573d1626c67ca2e2846" --no-build-isolation

install_one PyTurboJPEG \
  pip install "git+https://github.com/lilohuang/PyTurboJPEG.git@ef7660a0e738f49a33d0a144d1e573c7f4eabfcc" --no-build-isolation

install_one imaug \
  pip install "git+https://github.com/imaug/imaug.git" --no-build-isolation

install_one smplfitter \
  pip install smplfitter --no-build-isolation

# CUDA-heavy: need SKIP_DASH / FORCE_CUDA already exported
install_one kaolin \
  pip install "git+https://github.com/NVIDIAGameWorks/kaolin.git" --no-build-isolation

install_one nvdiffrast \
  pip install "git+https://github.com/NVlabs/nvdiffrast.git" --no-build-isolation

install_one pytorch3d \
  pip install "git+https://github.com/facebookresearch/pytorch3d.git" --no-build-isolation

# Optional speedup; ignore failure
pip install "xformers==0.0.29.post3" --no-build-isolation || echo "WARN: xformers skipped"

# --- 3) Smoke test what the OakInk full pipeline imports ---
echo
echo "[3/3] Smoke check ..."
python - <<'PY'
import importlib
needed = [
    "torch", "cv2", "numpy", "einops", "videoio", "omegaconf",
    "smplx", "trimesh", "h5py", "joblib", "skimage", "yacs",
]
optional = ["kaolin", "pytorch3d", "nvdiffrast", "chumpy", "mediapipe"]
bad = []
for m in needed:
    try:
        importlib.import_module(m)
        print("OK ", m)
    except Exception as e:
        print("MISS", m, "->", e)
        bad.append(m)
for m in optional:
    try:
        importlib.import_module(m)
        print("OK ", m, "(optional)")
    except Exception as e:
        print("WARN", m, "->", e)
import torch
print("torch", torch.__version__, "cuda", torch.cuda.is_available())
raise SystemExit(1 if bad else 0)
PY
SMOKE=$?

echo
echo "============================================================"
if [ ${#FAILS[@]} -gt 0 ]; then
  echo "Package steps that failed: ${FAILS[*]}"
fi
if [ "$SMOKE" -ne 0 ]; then
  echo "Smoke check FAILED — fix MISS packages above, then re-run this script."
  exit 1
fi
echo "Core deps OK. Re-submit with:"
echo "  bash slurm/submit_cari4d_full.sh"
echo "If a later job hits ModuleNotFoundError for an optional package,"
echo "re-run only that install_one line from this script."
echo "============================================================"
exit 0
