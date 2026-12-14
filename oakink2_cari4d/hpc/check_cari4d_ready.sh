#!/bin/bash
# Print what's missing before a full CARI4D run.
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
C="$REPO_ROOT/CARI4D"
ok=0
bad=0
check() {
  local path="$1" msg="$2"
  if [ -e "$path" ]; then
    echo "OK  $msg"
    ok=$((ok+1))
  else
    echo "MISS $msg  ($path)"
    bad=$((bad+1))
  fi
}

echo "Repo: $REPO_ROOT"
check "$C/unidepth" "UniDepth package"
check "$C/weights/nlf_l_multi_0.3.2.torchscript" "NLF torchscript"
check "$C/experiments/cari4d-release/step031397.pth" "CoCoNet checkpoint"
check "$C/data/smpl/smplh/SMPLH_female.pkl" "SMPL-H female"
check "$C/data/smpl/smplh/SMPLH_male.pkl" "SMPL-H male"

# FoundationPose weights: any .pth under weights besides nlf
if ls "$C"/weights/*.pth >/dev/null 2>&1 || ls "$C"/weights/**/*.pth >/dev/null 2>&1; then
  echo "OK  some FoundationPose/other .pth under weights/"
  ok=$((ok+1))
else
  echo "MISS FoundationPose weights under CARI4D/weights/ (see CARI4D README Drive link)"
  bad=$((bad+1))
fi

python - <<'PY' 2>/dev/null || echo "MISS python import torch"
import torch
print("OK  torch", torch.__version__, "cuda", torch.cuda.is_available())
PY

echo
echo "summary: ok=$ok miss=$bad"
if [ "$bad" -gt 0 ]; then
  echo "Fix misses using oakink2_cari4d/hpc/GUIDE_FULL_CARI4D.md section A/B"
  exit 1
fi
echo "Ready for export + run_cari4d_full.sh"
