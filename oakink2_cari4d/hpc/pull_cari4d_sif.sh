#!/bin/bash
# Pull official CARI4D Docker image into Apptainer SIF (Torch has no Docker daemon).
# Run on a compute node (not login): network + disk heavy.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
OUT_DIR="${OUT_DIR:-/scratch/$USER/containers}"
SIF="${SIF:-$OUT_DIR/cari4d.sif}"
mkdir -p "$OUT_DIR"

mkdir -p "$OUT_DIR/cache" "$OUT_DIR/tmp"
export SINGULARITY_CACHEDIR="${SINGULARITY_CACHEDIR:-$OUT_DIR/cache}"
export SINGULARITY_TMPDIR="${SINGULARITY_TMPDIR:-$OUT_DIR/tmp}"
export APPTAINER_CACHEDIR="${APPTAINER_CACHEDIR:-$SINGULARITY_CACHEDIR}"
export APPTAINER_TMPDIR="${APPTAINER_TMPDIR:-$SINGULARITY_TMPDIR}"

PULL_BIN=apptainer
command -v apptainer >/dev/null 2>&1 || PULL_BIN=singularity
if ! command -v "$PULL_BIN" >/dev/null 2>&1; then
  if [ -x /share/apps/apptainer/1.5.3/bin/apptainer ]; then
    export PATH=/share/apps/apptainer/1.5.3/bin:$PATH
    PULL_BIN=apptainer
  elif command -v singularity >/dev/null 2>&1; then
    PULL_BIN=singularity
  else
    echo "ERROR: neither apptainer nor singularity found"
    exit 1
  fi
fi

echo "Pulling with $PULL_BIN -> $SIF"
echo "  CACHEDIR=$SINGULARITY_CACHEDIR"
echo "  TMPDIR=$SINGULARITY_TMPDIR"
echo "(layers already in cache are reused; extract/SIF still takes time)"
"$PULL_BIN" pull --force "$SIF" docker://xiexh20/cari4d:latest

ls -lh "$SIF"
echo "OK. Next: bash slurm/submit_cari4d_full_apptainer.sh"
