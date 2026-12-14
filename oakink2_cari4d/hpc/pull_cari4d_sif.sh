#!/bin/bash
# Pull official CARI4D Docker image into Apptainer SIF (Torch has no Docker daemon).
# Run on a compute node (not login): network + disk heavy.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
OUT_DIR="${OUT_DIR:-/scratch/$USER/containers}"
SIF="${SIF:-$OUT_DIR/cari4d.sif}"
mkdir -p "$OUT_DIR"

echo "Pulling docker://xiexh20/cari4d:latest -> $SIF"
echo "(large download; can take a while)"
apptainer pull --force "$SIF" docker://xiexh20/cari4d:latest

ls -lh "$SIF"
echo "OK. Next: bash slurm/submit_cari4d_full_apptainer.sh"
