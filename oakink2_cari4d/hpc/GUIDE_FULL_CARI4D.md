# 完整跑 CARI4D（OakInk 样本）— HPC 步骤

目标：得到真正的 `cari4d_pose/*_cari4d.mp4`（不是 PENDING 占位）。

> 预计：**第一次 数小时～一天**（装依赖 + 下权重 + 跑流水线）。  
> 必须在 **A100 作业**里跑推理；装依赖可在 interactive / A100。

---

## 总览

| 阶段 | 做什么 | 大约耗时 |
|------|--------|----------|
| A | 装齐 CARI4D Python 依赖 | 1–3h |
| B | 下载权重 / SMPL-H | 0.5–2h（需申请/登录） |
| C | OakInk → CARI4D 输入（mask/mesh/关键点） | 10–30min |
| D | 跑完整 demo-custom 流水线 | 1–3h / 短序列 |

---

## A. 安装 CARI4D 依赖（A100 或 interactive）

```bash
cd /scratch/$USER/PoseReconstruction

# 推荐：用 A100 sbatch 装（并行编译 + 只编 sm_80，比 interactive 快）
bash slurm/submit_install_cari4d_deps.sh
# 看进度：
#   tail -f logs/cari4d_deps-<JOBID>.out

# 或已在 GPU 节点上直接装：
# conda activate cari4d && bash oakink2_cari4d/hpc/install_cari4d_deps.sh
```

脚本已内置这些坑，不必再一个个手动装：

- `--no-build-isolation`（修 chumpy）
- `KAOLIN_SKIP_DASH_BUILD=1`（免 Node.js）
- `FORCE_CUDA=1`（有 GPU 时）
- 先装 PyPI，再单独装 `git+` 包（避免一个失败整份中断）
- 钉死 `mediapipe<0.10.21` 与 OpenCV 4.x / `numpy<2`

> pip 的 dependency conflict **警告**可先忽略；以脚本末尾 Smoke check 为准。

### 更推荐：官方 Docker 镜像 → Apptainer（免 conda 装一堆包）

Torch **不能直接用 Docker**，用 Apptainer 拉同一镜像：

```bash
cd /scratch/$USER/PoseReconstruction

# 1) 计算节点拉取（很大，需排队；产物 containers/cari4d.sif）
bash slurm/submit_pull_cari4d_sif.sh
# tail -f logs/cari4d_sif-<JOBID>.out

# 2) 权重 / SMPL-H / export 仍放在宿主机仓库里（和以前一样）

# 3) 用镜像跑完整推理（不再依赖 cari4d conda 里那些编译包）
bash slurm/submit_cari4d_full_apptainer.sh
```

说明：镜像提供软件环境；OakInk 数据、FoundationPose/CoCoNet/SMPL-H 权重仍用你已下载到仓库的路径。

按 `CARI4D/README.md` 继续：

```bash
# UniDepth
git clone https://github.com/lpiccinelli-eth/UniDepth.git
mv UniDepth/unidepth . && rm -rf UniDepth

# VolumetricSMPL + patch
git clone https://github.com/markomih/VolumetricSMPL.git
cd VolumetricSMPL && git apply ../scripts/volumetric_smplh.patch
find . -maxdepth 1 -type f -delete
mv VolumetricSMPL/*.py . && rm -r VolumetricSMPL && cd ..

# NLF weights
mkdir -p weights
wget -O weights/nlf_l_multi_0.3.2.torchscript \
  https://github.com/isarandi/nlf/releases/download/v0.3.2/nlf_l_multi_0.3.2.torchscript
```

FoundationPose 权重：从 [Google Drive](https://drive.google.com/drive/folders/1DFezOAD0oD1BblsXVxqDsl8fj0qzB82i) 下到 `CARI4D/weights/`。

CoCoNet：

```bash
# 需能访问 HuggingFace nvidia/CARI4D
mkdir -p experiments/cari4d-release
# 下载 step031397.pth -> experiments/cari4d-release/step031397.pth
```

SMPL-H：从 MANO 官网申请，放到 `data/smpl/smplh/`（见 CARI4D README）。

---

## B. 检查清单

在仓库根目录：

```bash
bash oakink2_cari4d/hpc/check_cari4d_ready.sh
```

全部 OK 再进入 C/D。

---

## C. 导出 OakInk → CARI4D 输入

（可在 interactive；已有 `data/oakink2` 时）

```bash
cd ~/PoseReconstruction
conda activate cari4d
python oakink2_cari4d/export_oakink_cari4d_inputs.py \
  --oakink2_root data/oakink2 \
  --max_frames 120 --stride 3
```

生成：

```text
data/cari4d-demo/oakink2_full/
  videos/*.0.color.mp4
  masks/*_masks_k0.h5
  packed/*_GT-packed.pkl
  meshes_hy3d/<seq>_000_rgba/<seq>_000_align.obj
```

说明：这里用绿幕抠人 + 投影物体 mask，物体用 OakInk mesh（归一化），关键点用 MediaPipe，**跳过 SAM3/Hunyuan3D**，以便尽快跑通 CARI4D 主干。

---

## D. 提交完整推理（A100 + sbatch）

```bash
cd ~/PoseReconstruction
bash slurm/submit_cari4d_full.sh
```

或：

```bash
sbatch --job-name=cari4d_full \
  --account=cfg3_dsrp-2026fa --partition=c12m85-a100-1 \
  --gres=gpu:1 --cpus-per-task=8 --mem=64G --time=8:00:00 \
  --export=NONE \
  --output=logs/cari4d_full-%j.out --error=logs/cari4d_full-%j.err \
  --wrap='source $HOME/miniconda3/etc/profile.d/conda.sh && conda activate cari4d && cd $HOME/PoseReconstruction && bash oakink2_cari4d/hpc/run_cari4d_full.sh'
```

看日志：

```bash
tail -f logs/cari4d_full-*.out
```

成功后结果：

```text
data/cari4d-demo/oakink2_full/cari4d_pose/*_cari4d.mp4
```

用 `view_videos.ipynb` / `serve_compare_ui.sh` 看左右对比。

---

## 常见失败

| 错误 | 处理 |
|------|------|
| no module unidepth / nlf | 按 A 装子模块与权重 |
| SMPL / smplh missing | 放好 `data/smpl/smplh/*.pkl` |
| FoundationPose weight | 放好 `weights/` |
| CoCoNet ckpt missing | `experiments/cari4d-release/step031397.pth` |
| OOM | `run_cari4d_full.sh` 里把 `batch_size=64` 改 `32` |
| joints 全 0 | `pip install mediapipe` 后重跑 export |
