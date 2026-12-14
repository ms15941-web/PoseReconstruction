#!/bin/bash
# Stage 2: download OakInk sample + write GT pose mp4.
# Requires activated cari4d env.
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$REPO_ROOT"

SEQ="${SEQ:-scene_01__A001++seq__d2192b41c9cddfd3f632__2023-04-27-18-43-22}"

python oakink2_cari4d/download_oakink2_sample.py --root data/oakink2
python oakink2_cari4d/prepare_oakink2_for_cari4d.py \
  --oakink2_root data/oakink2 \
  --seq "$SEQ" \
  --max_frames "${MAX_FRAMES:-120}" \
  --stride "${STRIDE:-3}" \
  --fps "${FPS:-12}"

echo
echo "GT video:"
ls -lah data/cari4d-demo/oakink2/"$SEQ"/gt_pose/*.mp4
echo
echo "Copy to laptop, e.g.:"
echo "  scp $USER@login.torch.hpc.nyu.edu:$REPO_ROOT/data/cari4d-demo/oakink2/$SEQ/gt_pose/*.mp4 ~/Downloads/"
