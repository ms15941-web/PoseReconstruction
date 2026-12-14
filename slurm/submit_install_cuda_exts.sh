#!/bin/bash
# Submit only nvdiffrast / pytorch3d / kaolin install on A100.
set -euo pipefail
source "$(dirname "$0")/common.sh"

PART="${PART:-${SBATCH_PARTITION:-c12m85-a100-1}}"
ACCT="${ACCT:-${SBATCH_ACCOUNT:-cfg3_dsrp-2026fa}}"
TIME="${TIME:-6:00:00}"
CPUS="${CPUS:-8}"
MEM="${MEM:-64G}"

chmod +x oakink2_cari4d/hpc/*.sh 2>/dev/null || true
mkdir -p logs

CONDA_SH_DEFAULT="${CONDA_SH:-$HOME/miniconda3/etc/profile.d/conda.sh}"
CONDA_ENV_DEFAULT="${CONDA_ENV:-cari4d}"
REPO="$(pwd)"

echo "Submitting cari4d_cuda_exts"
echo "  partition=$PART account=$ACCT time=$TIME cpus=$CPUS"

j=$(sbatch --parsable -J cari4d_cuda \
  --partition="$PART" --account="$ACCT" --time="$TIME" \
  --gres=gpu:1 --cpus-per-task="$CPUS" --mem="$MEM" \
  --export=NONE \
  --output=logs/cari4d_cuda-%j.out \
  --error=logs/cari4d_cuda-%j.err \
  --wrap="source ${CONDA_SH_DEFAULT} && conda activate ${CONDA_ENV_DEFAULT} && cd ${REPO} && export MAX_JOBS=${CPUS} CMAKE_BUILD_PARALLEL_LEVEL=${CPUS} TORCH_CUDA_ARCH_LIST=8.0 && source oakink2_cari4d/hpc/setup_cuda_env.sh && bash oakink2_cari4d/hpc/install_cuda_exts.sh")

echo "cari4d_cuda=$j"
echo "logs: logs/cari4d_cuda-${j}.out  logs/cari4d_cuda-${j}.err"
echo "watch: tail -f logs/cari4d_cuda-${j}.out"
squeue -u "$USER"
