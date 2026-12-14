#!/usr/bin/env bash
# Run CARI4D on a prepared OakInk2 sequence (requires NVIDIA CUDA + full CARI4D env).
# Prerequisites (see CARI4D/docs/custom_video.md):
#   1. Masks HDF5, object mesh, 2D keypoints prepared under data/cari4d-demo/oakink2/<seq>/
#   2. Or run the auto-prep helpers after installing SAM3 / Hunyuan3D / Sapiens.
#
# Usage:
#   bash oakink2_cari4d/run_cari4d_oakink2.sh --seq scene_01__A001++seq__d2192b41c9cddfd3f632__2023-04-27-18-43-22

set -euo pipefail

SEQ="${1:-}"
if [[ "${1:-}" == "--seq" ]]; then
  SEQ="${2:-}"
fi
if [[ -z "${SEQ}" ]]; then
  echo "Usage: $0 --seq <oakink2_seq_key>"
  exit 1
fi

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
CARI4D_DIR="${ROOT}/CARI4D"
PREP_DIR="${ROOT}/data/cari4d-demo/oakink2/${SEQ}"
VIDEO="${PREP_DIR}/videos/${SEQ}.0.color.mp4"

if [[ ! -f "${VIDEO}" ]]; then
  echo "Missing RGB video: ${VIDEO}"
  echo "Run: python oakink2_cari4d/prepare_oakink2_for_cari4d.py --seq ${SEQ}"
  exit 1
fi

# Detect CUDA
if ! python - <<'PY'
import sys
try:
    import torch
    ok = torch.cuda.is_available()
except Exception:
    ok = False
sys.exit(0 if ok else 1)
PY
then
  echo "ERROR: CUDA GPU not available. CARI4D cannot run on this machine."
  echo "Prepare data here, then run this script on an NVIDIA host."
  exit 2
fi

cd "${CARI4D_DIR}"

masks_root="${PREP_DIR}/masks"
packed_root="${PREP_DIR}/packed"
hy3d_root="${PREP_DIR}/meshes_hy3d"
nlf_path="${PREP_DIR}/nlf"
fp_root="${PREP_DIR}/fp"
coconet_out="${ROOT}/output/coconet"
cari4d_pose_dir="${PREP_DIR}/cari4d_pose"
mkdir -p "${cari4d_pose_dir}"

echo "=== CARI4D on OakInk2: ${SEQ} ==="
echo "video=${VIDEO}"

# Expect masks / packed / hy3d already prepared for wild-video style layout.
if [[ ! -d "${masks_root}" ]]; then
  echo "Missing masks at ${masks_root}. Follow CARI4D/docs/custom_video.md (SAM3)."
  exit 3
fi

# Reuse wild-video pipeline from scripts/demo-custom.sh with OakInk2 paths.
bash -c "
set -e
video='${VIDEO}'
video_prefix=\$(basename \"\$video\" | cut -d. -f1)
video_dir=\$(dirname \"\$video\")
masks_root='${masks_root}'
packed_root='${packed_root}'
hy3d_root='${hy3d_root}'
nlf_path='${nlf_path}'
fp_root='${fp_root}'
coconet_out='${coconet_out}'

python prep/unidepth_behave.py --wild_video --video \${video} -o \${video_dir}
python prep/run_nlf_sepK.py -o \${nlf_path} --masks_root \${masks_root} --video \${video} --wild_video
python prep/fit_smplh_global.py --wild_video --video \${video} --packed_root \${packed_root} --masks_root \${masks_root} --nlf_path=\${nlf_path}
python prep/align_monod2hum.py --wild_video --nlf_path \${nlf_path}-opt --masks_root \${masks_root} --video \${video}
video=\${video_dir}-aligned/\${video_prefix}.0.color.mp4
python tools/estimate_scale_video.py --wild_video --video \${video} --masks_root \${masks_root} --hy3d_root \${hy3d_root} -o \${hy3d_root}-metric
python prep/fp_hy3d_track.py --viz_path x --wild_video --kid 0 --masks_root \${masks_root} --hy3d_root=\${hy3d_root}-metric --video \${video} -o \${fp_root}
python run_horefine.py config=learning/configs/cari4d-release.yml split_file=splits/demo-behave.json \
  use_sel_view=True render_video=True identifier=_oakink2 use_intermediate=False data_name=test-only \
  hy3d_meshes_root=\${hy3d_root}-metric masks_root=\${masks_root} fp_root=\${fp_root} nlf_root=\${nlf_path}-opt \
  video=\${video} cam_id=0 wild_video=True outpath=\${coconet_out}
python learning/training/opt_refineout.py num_steps=3000 w_acc_v=600 w_contact=300 save_name=optv2 batch_size=64 \
  opt_rot=True opt_trans=True w_temp=1000 w_sil=0.002 w_contact=200.0 w_pen=2.0 w_j2d=0.006 \
  opt_smpl_trans=False opt_betas=False \
  pth_file=\${coconet_out}/cari4d-release+step031397_oakink2/\${video_prefix}.pth wild_video=True use_input=True \
  video_root=\$(dirname \"\$video\") packed_root=\${packed_root} masks_root=\${masks_root} \
  hy3d_meshes_root=\${hy3d_root}-metric outpath=${ROOT}/output/opt
"

# Collect rendered pose video into compare folder if present
find "${ROOT}/output" -type f -name "*${SEQ}*.mp4" -print0 2>/dev/null | while IFS= read -r -d '' f; do
  cp -f "$f" "${cari4d_pose_dir}/"
done
echo "Pose videos copied to ${cari4d_pose_dir}"
echo "Open UI: python oakink2_cari4d/compare_ui.py"
