# OakInk2 × CARI4D

Download a small [OakInk2](https://oakink.net/v2/) sample, convert it to CARI4D-style inputs, render OakInk2 GT pose overlays, and compare against CARI4D outputs in a Gradio UI.

## Why CUDA matters

CARI4D (UniDepth / NLF / FoundationPose / CoCoNet) **requires an NVIDIA CUDA GPU**.  
On Apple Silicon this repo still:

1. downloads OakInk2 samples  
2. builds RGB + GT pose videos  
3. launches the comparison UI  
4. ships a runner script for a CUDA machine  

## Quick start (this Mac)

```bash
cd "/Users/minchengshen/Desktop/Learning/Carlos's Project/PoseModel/code"
source .venv/bin/activate

# 1) ~1.6GB sequence + objects + annotation
python oakink2_cari4d/download_oakink2_sample.py --root data/oakink2

# 2) RGB video + GT object-pose overlay
python oakink2_cari4d/prepare_oakink2_for_cari4d.py \
  --oakink2_root data/oakink2 \
  --seq scene_01__A001++seq__d2192b41c9cddfd3f632__2023-04-27-18-43-22 \
  --max_frames 240 --stride 2

# 3) Side-by-side UI (already serving if you just ran the agent)
python oakink2_cari4d/compare_ui.py --port 7860
```

Open http://127.0.0.1:7860  

Left = OakInk2 GT object-pose overlay; right = CARI4D result (or a CUDA-pending placeholder on this Mac).

## CARI4D on NVIDIA GPU

1. Install CARI4D env (see `CARI4D/README.md`) and weights.  
2. Prepare masks / keypoints / Hunyuan3D mesh per `CARI4D/docs/custom_video.md` under  
   `data/cari4d-demo/oakink2/<seq>/{masks,packed,meshes_hy3d}`.  
3. Run:

```bash
bash oakink2_cari4d/run_cari4d_oakink2.sh --seq <SEQ>
```

Rendered mp4s are copied to `data/cari4d-demo/oakink2/<seq>/cari4d_pose/` and appear on the right pane of the UI.

## Notes

- OakInk2 human GT uses **SMPL-X** (license-gated). Without `asset/smplx_v1_1`, the GT video overlays **object meshes + a body-root marker**, not a full body mesh.  
- OakInk2 is **bimanual hand–object**; CARI4D targets **single human + single object** from monocular RGB — pick a segment that fits that assumption for fair comparison.  
- Default sample sequence: `scene_01__A001++seq__d2192b41c9cddfd3f632__2023-04-27-18-43-22` (~1.56 GB).
