#!/bin/bash
# Install only the three failed CUDA extensions (separate, verbose).
# Run on A100 via: bash slurm/submit_install_cuda_exts.sh
set -uo pipefail

echo "============================================================"
echo "CUDA extensions only: nvdiffrast -> pytorch3d -> kaolin"
echo "  python: $(which python)"
python -c "import torch; print('  torch', torch.__version__, 'cuda', torch.cuda.is_available()); print('  GPU', torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)"
echo "============================================================"

export FORCE_CUDA=1
export KAOLIN_SKIP_DASH_BUILD=1
export MAX_JOBS="${MAX_JOBS:-8}"
export CMAKE_BUILD_PARALLEL_LEVEL="${CMAKE_BUILD_PARALLEL_LEVEL:-$MAX_JOBS}"
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-8.0}"

pip install -U pip setuptools wheel ninja

FAILS=()
run() {
  local name="$1"; shift
  echo
  echo "======== START $name ========"
  if "$@"; then
    echo "======== OK $name ========"
  else
    echo "======== FAIL $name ========"
    FAILS+=("$name")
  fi
}

run nvdiffrast \
  pip install "git+https://github.com/NVlabs/nvdiffrast.git" --no-build-isolation -v

run pytorch3d \
  pip install "git+https://github.com/facebookresearch/pytorch3d.git" --no-build-isolation -v

run kaolin \
  pip install "git+https://github.com/NVIDIAGameWorks/kaolin.git" --no-build-isolation -v

echo
echo "======== import check ========"
python - <<'PY'
for m, p in [("nvdiffrast","nvdiffrast.torch"), ("pytorch3d","pytorch3d"), ("kaolin","kaolin")]:
    try:
        __import__(p)
        print("OK ", m)
    except Exception as e:
        print("MISS", m, e)
PY

echo
if [ ${#FAILS[@]} -gt 0 ]; then
  echo "Failed: ${FAILS[*]}"
  echo "Scroll up in this log for the first real error of each FAIL block."
  exit 1
fi
echo "All three CUDA extensions OK."
exit 0
