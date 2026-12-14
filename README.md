# PoseReconstruction

Local development → push to GitHub → pull & run on NYU Torch HPC (GPU).

- Upstream method: [CARI4D](https://github.com/NVlabs/CARI4D) (category-agnostic 4D human–object reconstruction)
- Helpers: `oakink2_cari4d/` (OakInk2 sample download, GT overlay, compare UI, HPC runner)

## Repo layout

```
CARI4D/              # CARI4D source (from NVlabs)
oakink2_cari4d/      # OakInk2 ↔ CARI4D scripts + compare UI
data/                # NOT in git — download on the run machine
output/              # NOT in git
```

## Local Mac (no CUDA)

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r oakink2_cari4d/requirements-local.txt   # if present
# or: pip install opencv-python-headless numpy pillow trimesh imageio imageio-ffmpeg tqdm scipy torch --index-url https://download.pytorch.org/whl/cpu

python oakink2_cari4d/download_oakink2_sample.py
python oakink2_cari4d/prepare_oakink2_for_cari4d.py
python oakink2_cari4d/compare_ui.py --port 7860
```

## Cloud (NYU Torch) — pull & run

```bash
# on login node
cd /scratch/$USER   # or your project dir
git clone https://github.com/ms15941-web/PoseReconstruction.git
cd PoseReconstruction

# request 1x A100 (edit account/partition if needed)
srun --account=cfg3 --partition=c12m85-a100-1 --gres=gpu:1 \
  --cpus-per-task=8 --mem=64G --time=4:00:00 --pty /bin/bash

# then on the compute node: create env, install CARI4D deps, download weights/data, run
# see CARI4D/README.md and oakink2_cari4d/README.md
```

### Sync after local changes

```bash
# local
git add -A && git commit -m "..." && git push

# cloud
git pull
```

Do **not** commit `data/` or model weights — download those on the HPC side.
