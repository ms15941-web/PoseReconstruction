#!/bin/bash
# Start the OakInk RGB / GT pose / CARI4D compare web UI on this node.
# Run inside your OOD Jupyter terminal (interactive node is fine — UI needs no GPU).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$REPO_ROOT"

PORT="${PORT:-8765}"
HOST="${HOST:-0.0.0.0}"
ROOT="${ROOT:-data/cari4d-demo/oakink2}"

# Prefer cari4d env if available
if [ -f "$HOME/miniconda3/etc/profile.d/conda.sh" ]; then
  # shellcheck disable=SC1091
  source "$HOME/miniconda3/etc/profile.d/conda.sh"
  conda activate cari4d 2>/dev/null || true
fi

NODE="$(hostname -f 2>/dev/null || hostname)"
echo "============================================================"
echo "Serving UI from: $REPO_ROOT"
echo "Video root:      $ROOT"
echo "Bind:            http://$HOST:$PORT/"
echo
echo "On Open OnDemand, try one of these in your browser"
echo "(replace OOD_BASE with your portal, e.g. https://ood.hpc.nyu.edu ):"
echo "  OOD_BASE/rnode/${NODE}/${PORT}/"
echo "  OOD_BASE/node/${NODE}/${PORT}/"
echo
echo "If reverse proxy is disabled, use the Jupyter notebook instead:"
echo "  oakink2_cari4d/hpc/view_videos.ipynb"
echo "============================================================"

python oakink2_cari4d/compare_ui.py --host "$HOST" --port "$PORT" --root "$ROOT"
