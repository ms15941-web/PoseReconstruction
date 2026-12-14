#!/bin/bash
# Full CARI4D wild-video pipeline on an exported OakInk sample.
# Prerequisites (see GUIDE_FULL_CARI4D.md):
#   - cari4d conda env with CARI4D/requirements installed
#   - UniDepth / NLF / FoundationPose / CoCoNet weights + SMPL-H
#   - export_oakink_cari4d_inputs.py already run
#
# Usage on GPU node / via sbatch:
#   bash oakink2_cari4d/hpc/run_cari4d_full.sh \
#     data/cari4d-demo/oakink2_full/videos/OakInk_..._wild.0.color.mp4
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$REPO_ROOT"

VIDEO="${1:-}"
if [ -z "$VIDEO" ]; then
  VIDEO=$(ls data/cari4d-demo/oakink2_full/videos/*.0.color.mp4 2>/dev/null | head -1 || true)
fi
if [ -z "$VIDEO" ] || [ ! -f "$VIDEO" ]; then
  echo "ERROR: pass video path or run export first."
  echo "  python oakink2_cari4d/export_oakink_cari4d_inputs.py"
  exit 1
fi

VIDEO="$(cd "$(dirname "$VIDEO")" && pwd)/$(basename "$VIDEO")"
video_prefix=$(basename "$VIDEO" | cut -d. -f1)
video_dir=$(dirname "$VIDEO")
OUT_BASE="$(cd "$(dirname "$video_dir")" && pwd)"   # .../oakink2_full

masks_root="$OUT_BASE/masks"
packed_root="$OUT_BASE/packed"
hy3d_root="$OUT_BASE/meshes_hy3d"
nlf_path="$OUT_BASE/nlf"
fp_root="$OUT_BASE/fp-hy3d3-track"
coconet_out="$REPO_ROOT/output/coconet"
opt_out="$REPO_ROOT/output/opt"
pose_copy_dir="$OUT_BASE/../oakink2/${video_prefix}/cari4d_pose"
# also copy under oakink2_full for UI
pose_copy_dir2="$OUT_BASE/cari4d_pose"

echo "============================================================"
echo "CARI4D FULL  video=$VIDEO"
echo "masks=$masks_root  packed=$packed_root  hy3d=$hy3d_root"
echo "============================================================"

# Activate conda if possible
if [ -f "${CONDA_SH:-$HOME/miniconda3/etc/profile.d/conda.sh}" ]; then
  # shellcheck disable=SC1090
  source "${CONDA_SH:-$HOME/miniconda3/etc/profile.d/conda.sh}"
  conda activate "${CONDA_ENV:-cari4d}"
fi

python - <<'PY'
import torch
assert torch.cuda.is_available(), "Need GPU/CUDA for full CARI4D"
print("GPU:", torch.cuda.get_device_name(0))
PY

# Work from CARI4D package root (imports expect this)
cd "$REPO_ROOT/CARI4D"
export PYTHONPATH="$REPO_ROOT/CARI4D:${PYTHONPATH:-}"

# Soft-link data paths so relative demo-custom paths resolve if needed
mkdir -p data/cari4d-demo/oakink2_full
ln -sfn "$OUT_BASE/videos" data/cari4d-demo/oakink2_full/videos
ln -sfn "$masks_root" data/cari4d-demo/oakink2_full/masks
ln -sfn "$packed_root" data/cari4d-demo/oakink2_full/packed
ln -sfn "$hy3d_root" data/cari4d-demo/oakink2_full/meshes_hy3d

# Relocate video path into CARI4D-relative form when possible
REL_VIDEO="$REPO_ROOT/CARI4D/data/cari4d-demo/oakink2_full/videos/$(basename "$VIDEO")"
if [ ! -e "$REL_VIDEO" ]; then
  mkdir -p "$(dirname "$REL_VIDEO")"
  ln -sfn "$VIDEO" "$REL_VIDEO"
fi
video="$REL_VIDEO"
video_dir=$(dirname "$video")

set -x

# Step 1: UniDepth
python prep/unidepth_behave.py --wild_video --video "${video}" -o "${video_dir}"

# Step 2: NLF
python prep/run_nlf_sepK.py -o "${nlf_path}" --masks_root "${masks_root}" --video "${video}" --wild_video

# Step 3: SMPL-H global fit
python prep/fit_smplh_global.py --wild_video --video "${video}" --packed_root "${packed_root}" \
  --masks_root "${masks_root}" --nlf_path="${nlf_path}"

# Step 4: align depth to human
python prep/align_monod2hum.py --wild_video --nlf_path "${nlf_path}-opt" \
  --masks_root "${masks_root}" --video "${video}"

video="${video_dir}-aligned/${video_prefix}.0.color.mp4"

# Step 5: object metric scale
python tools/estimate_scale_video.py --wild_video --video "${video}" \
  --masks_root "${masks_root}" --hy3d_root "${hy3d_root}" -o "${hy3d_root}-metric"

# Step 6: FoundationPose tracking
python prep/fp_hy3d_track.py --viz_path x --wild_video --kid 0 \
  --masks_root "${masks_root}" --hy3d_root="${hy3d_root}-metric" \
  --video "${video}" -o "${fp_root}"

# Step 7: CoCoNet
python run_horefine.py config=learning/configs/cari4d-release.yml split_file=splits/demo-behave.json \
  use_sel_view=True render_video=True identifier=_oakink2 use_intermediate=False data_name=test-only \
  hy3d_meshes_root="${hy3d_root}-metric" \
  masks_root="${masks_root}" \
  fp_root="${fp_root}" \
  nlf_root="${nlf_path}-opt" \
  video="${video}" cam_id=0 wild_video=True \
  outpath="${coconet_out}"

# Step 8: joint optimization
python learning/training/opt_refineout.py num_steps=3000 w_acc_v=600 w_contact=300 save_name=optv2 batch_size=64 \
  opt_rot=True opt_trans=True w_temp=1000 w_sil=0.002 w_contact=200.0 w_pen=2.0 w_j2d=0.006 \
  opt_smpl_trans=False opt_betas=False \
  pth_file="${coconet_out}/cari4d-release+step031397_oakink2/${video_prefix}.pth" \
  wild_video=True use_input=True \
  video_root="$(dirname "$video")" \
  packed_root="${packed_root}" \
  masks_root="${masks_root}" \
  hy3d_meshes_root="${hy3d_root}-metric" \
  outpath="${opt_out}"

set +x

# Collect rendered videos for compare UI
mkdir -p "$pose_copy_dir2"
find "$opt_out" "$coconet_out" -type f -name "*.mp4" 2>/dev/null | while read -r f; do
  cp -f "$f" "$pose_copy_dir2/"
done
# Prefer non-PENDING name for UI
if ls "$pose_copy_dir2"/*.mp4 >/dev/null 2>&1; then
  first=$(ls "$pose_copy_dir2"/*.mp4 | head -1)
  cp -f "$first" "$pose_copy_dir2/${video_prefix}_cari4d.mp4"
fi

echo "DONE. Pose videos in: $pose_copy_dir2"
ls -lah "$pose_copy_dir2" || true
