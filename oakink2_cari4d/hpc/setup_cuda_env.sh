#!/bin/bash
# Source this before building nvdiffrast / pytorch3d / kaolin.
# Sets CUDA_HOME via NYU Torch environment modules.
#
#   source oakink2_cari4d/hpc/setup_cuda_env.sh

# Make `module` available in non-interactive shells (sbatch --wrap)
if [ -f /etc/profile.d/modules.sh ]; then
  # shellcheck disable=SC1091
  source /etc/profile.d/modules.sh
elif [ -f /usr/share/Modules/init/bash ]; then
  # shellcheck disable=SC1091
  source /usr/share/Modules/init/bash
fi

# Prefer CUDA 12.x matching torch cu124; fall through if version missing
if [ -z "${CUDA_HOME:-}" ] || [ ! -x "${CUDA_HOME}/bin/nvcc" ]; then
  for m in \
      cuda/12.4.0 cuda/12.4 cuda/12.1.1 cuda/12.1 cuda/12.2 cuda/12.0 \
      cudatoolkit/12.4 cudatoolkit/12.1 \
      cuda
  do
    if module load "$m" 2>/dev/null; then
      echo "loaded module: $m"
      break
    fi
  done
fi

# Some modules set CUDA_ROOT / CUDA_PATH instead of CUDA_HOME
if [ -z "${CUDA_HOME:-}" ]; then
  if [ -n "${CUDA_ROOT:-}" ]; then
    export CUDA_HOME="$CUDA_ROOT"
  elif [ -n "${CUDA_PATH:-}" ]; then
    export CUDA_HOME="$CUDA_PATH"
  fi
fi

# Last-resort common installs (only if nvcc exists)
if [ -z "${CUDA_HOME:-}" ] || [ ! -x "${CUDA_HOME}/bin/nvcc" ]; then
  for d in /usr/local/cuda-12.4 /usr/local/cuda-12.1 /usr/local/cuda /share/apps/cuda/12.4 /share/apps/cuda/12.1; do
    if [ -x "$d/bin/nvcc" ]; then
      export CUDA_HOME="$d"
      break
    fi
  done
fi

if [ -z "${CUDA_HOME:-}" ] || [ ! -x "${CUDA_HOME}/bin/nvcc" ]; then
  echo "ERROR: CUDA_HOME / nvcc not found."
  echo "  On the GPU node run:  module avail cuda"
  echo "  then:                 module load cuda/<version>"
  echo "  and re-run install."
  return 1 2>/dev/null || exit 1
fi

export PATH="${CUDA_HOME}/bin:${PATH}"
export LD_LIBRARY_PATH="${CUDA_HOME}/lib64:${LD_LIBRARY_PATH:-}"
export FORCE_CUDA=1
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-8.0}"
export KAOLIN_SKIP_DASH_BUILD=1
export MAX_JOBS="${MAX_JOBS:-8}"
export CMAKE_BUILD_PARALLEL_LEVEL="${CMAKE_BUILD_PARALLEL_LEVEL:-$MAX_JOBS}"

echo "CUDA_HOME=$CUDA_HOME"
nvcc --version | head -n 5
