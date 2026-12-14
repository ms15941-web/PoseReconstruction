#!/bin/bash
# Source before building nvdiffrast / pytorch3d / kaolin.
# NYU Torch often has NO `module load cuda` — use conda nvcc instead.
#
#   source oakink2_cari4d/hpc/setup_cuda_env.sh

# Make `module` available in non-interactive shells (best-effort)
if [ -f /etc/profile.d/modules.sh ]; then
  # shellcheck disable=SC1091
  source /etc/profile.d/modules.sh 2>/dev/null || true
elif [ -f /usr/share/Modules/init/bash ]; then
  # shellcheck disable=SC1091
  source /usr/share/Modules/init/bash 2>/dev/null || true
fi

_try_modules() {
  for m in \
      cuda/12.4.0 cuda/12.4 cuda/12.1.1 cuda/12.1 cuda/12.2 cuda/12.0 \
      cudatoolkit/12.4 cudatoolkit/12.1 cuda
  do
    if module load "$m" 2>/dev/null; then
      echo "loaded module: $m"
      return 0
    fi
  done
  return 1
}

_try_modules || true

if [ -z "${CUDA_HOME:-}" ]; then
  if [ -n "${CUDA_ROOT:-}" ]; then
    export CUDA_HOME="$CUDA_ROOT"
  elif [ -n "${CUDA_PATH:-}" ]; then
    export CUDA_HOME="$CUDA_PATH"
  fi
fi

# Conda env as CUDA toolkit root (Torch-friendly path)
if [ -n "${CONDA_PREFIX:-}" ] && [ -x "${CONDA_PREFIX}/bin/nvcc" ]; then
  export CUDA_HOME="$CONDA_PREFIX"
fi

# Fallback known system paths
if [ -z "${CUDA_HOME:-}" ] || [ ! -x "${CUDA_HOME}/bin/nvcc" ]; then
  for d in /usr/local/cuda-12.4 /usr/local/cuda-12.1 /usr/local/cuda \
           /share/apps/cuda/12.4 /share/apps/cuda/12.1; do
    if [ -x "$d/bin/nvcc" ]; then
      export CUDA_HOME="$d"
      break
    fi
  done
fi

# Auto-install nvcc into current conda env if still missing
if [ -z "${CUDA_HOME:-}" ] || [ ! -x "${CUDA_HOME}/bin/nvcc" ]; then
  if [ -n "${CONDA_PREFIX:-}" ] && command -v conda >/dev/null 2>&1; then
    echo "No system CUDA toolkit; installing cuda-nvcc into conda env (cu12)..."
    conda install -y -c nvidia cuda-nvcc=12.4 cuda-libraries-dev=12.4 cuda-cudart-dev=12.4 \
      || conda install -y -c nvidia cuda-nvcc cuda-cudart-dev \
      || pip install nvidia-cuda-nvcc-cu12 nvidia-cuda-runtime-cu12
    if [ -x "${CONDA_PREFIX}/bin/nvcc" ]; then
      export CUDA_HOME="$CONDA_PREFIX"
    elif [ -x "${CONDA_PREFIX}/targets/x86_64-linux/bin/nvcc" ]; then
      # some nvidia conda layouts
      export CUDA_HOME="$CONDA_PREFIX"
      export PATH="${CONDA_PREFIX}/targets/x86_64-linux/bin:${PATH}"
    fi
  fi
fi

# Locate nvcc even if CUDA_HOME was wrong
if ! command -v nvcc >/dev/null 2>&1; then
  if [ -n "${CONDA_PREFIX:-}" ]; then
    for p in \
      "${CONDA_PREFIX}/bin/nvcc" \
      "${CONDA_PREFIX}/targets/x86_64-linux/bin/nvcc"
    do
      if [ -x "$p" ]; then
        export PATH="$(dirname "$p"):${PATH}"
        export CUDA_HOME="${CONDA_PREFIX}"
        break
      fi
    done
  fi
fi

if ! command -v nvcc >/dev/null 2>&1; then
  echo "ERROR: nvcc still not found (Torch has no cuda module)."
  echo "  In cari4d run:"
  echo "    conda install -y -c nvidia cuda-nvcc=12.4 cuda-cudart-dev=12.4"
  echo "    export CUDA_HOME=\$CONDA_PREFIX"
  echo "    which nvcc && nvcc --version"
  return 1 2>/dev/null || exit 1
fi

# If CUDA_HOME unset but nvcc exists, derive it
if [ -z "${CUDA_HOME:-}" ]; then
  _nvcc="$(command -v nvcc)"
  export CUDA_HOME="$(cd "$(dirname "$_nvcc")/.." && pwd)"
fi

export PATH="${CUDA_HOME}/bin:${PATH}"
export LD_LIBRARY_PATH="${CUDA_HOME}/lib64:${CUDA_HOME}/lib:${LD_LIBRARY_PATH:-}"
export FORCE_CUDA=1
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-8.0}"
export KAOLIN_SKIP_DASH_BUILD=1
export MAX_JOBS="${MAX_JOBS:-8}"
export CMAKE_BUILD_PARALLEL_LEVEL="${CMAKE_BUILD_PARALLEL_LEVEL:-$MAX_JOBS}"

echo "CUDA_HOME=$CUDA_HOME"
echo "nvcc: $(command -v nvcc)"
nvcc --version | head -n 5
