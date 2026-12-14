# NYU Torch：从零到 OakInk 样本结果（分阶段）

目标：在学校 HPC 上搭环境，先看到 **OakInk2 GT pose 视频**，再逐步跑到 **CARI4D 模型结果**。

你的账号信息（按需改）：
- NetID: `ms15941`
- Slurm account: `cfg3`
- Partition: `c12m85-a100-1`

---

## 阶段 0：登录 + 工作目录（login 节点即可）

```bash
# 1) SSH 登录 Torch（校外先 VPN）
ssh ms15941@login.torch.hpc.nyu.edu
# MFA：按提示去 https://microsoft.com/devicelogin 完成认证，回终端按 Enter

# 2) 确认家目录 / scratch
echo $HOME
ls /scratch/$USER 2>/dev/null || mkdir -p /scratch/$USER
cd /scratch/$USER

# 3) 拉代码
git clone https://github.com/ms15941-web/PoseReconstruction.git
cd PoseReconstruction
```

> 规则：**login 节点只做 git/下载/编辑**；装环境、跑 GPU 请用 `srun`/`sbatch` 进计算节点。

---

## 阶段 1：用集群自带 Anaconda 建环境（推荐，不必自己装 Miniconda）

NYU Torch 官方推荐：`module load anaconda3`，环境建在 `/scratch`，避免撑爆 home。

### 1.1 申请交互 GPU 节点

```bash
cd /scratch/$USER/PoseReconstruction

srun --account=cfg3 --partition=c12m85-a100-1 --gres=gpu:1 \
  --cpus-per-task=8 --mem=64G --time=4:00:00 --pty /bin/bash
```

成功后提示符不再是 `torch-login-*`。检查：

```bash
hostname
nvidia-smi
```

若 `--account=cfg3` 报错，先试 `--account=users`，或问组里要完整 account 名。

### 1.2 创建 conda 前缀环境（在计算节点上执行）

```bash
cd /scratch/$USER/PoseReconstruction
module purge
module load anaconda3/2024.02

# 包缓存放到 scratch，避免填满 home
mkdir -p /scratch/$USER/conda_pkgs
mkdir -p $HOME/.conda
# 若已有 pkgs 目录且不是软链，先备份再链
[ -e $HOME/.conda/pkgs ] && [ ! -L $HOME/.conda/pkgs ] && mv $HOME/.conda/pkgs $HOME/.conda/pkgs.bak
ln -sfn /scratch/$USER/conda_pkgs $HOME/.conda/pkgs

# 创建环境（约几分钟）
conda create -y -p /scratch/$USER/envs/cari4d python=3.10
source activate /scratch/$USER/envs/cari4d

# 验证
which python
python -V
```

### 1.3 安装 PyTorch（CUDA）+ OakInk 预处理依赖

```bash
# 先装 GPU 版 torch（版本可按节点 CUDA 微调）
pip install --upgrade pip
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124

python - <<'PY'
import torch
print('torch', torch.__version__)
print('cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
PY

# OakInk 下载 / GT 可视化所需
pip install -r oakink2_cari4d/requirements-local.txt
```

看到 `cuda True` 和 `A100`（或类似）即阶段 1 完成。

---

## 阶段 2：下载 OakInk 样本并生成 GT pose 视频（先能“看见结果”）

仍在计算节点、且已 `source activate /scratch/$USER/envs/cari4d`：

```bash
cd /scratch/$USER/PoseReconstruction

# 下载 ~1.6GB 序列 + 物体 + 标注
python oakink2_cari4d/download_oakink2_sample.py --root data/oakink2

# 生成 RGB + GT overlay + meta
python oakink2_cari4d/prepare_oakink2_for_cari4d.py \
  --oakink2_root data/oakink2 \
  --seq scene_01__A001++seq__d2192b41c9cddfd3f632__2023-04-27-18-43-22 \
  --max_frames 120 --stride 3 --fps 12
```

结果路径：

```text
data/cari4d-demo/oakink2/<seq>/gt_pose/*_gt_pose.mp4
data/cari4d-demo/oakink2/<seq>/videos/*.mp4
```

把 mp4 拷回本地看（在 **你的笔记本新开终端**，不要关 SSH 会话也行）：

```bash
# 本地执行
scp ms15941@login.torch.hpc.nyu.edu:/scratch/ms15941/PoseReconstruction/data/cari4d-demo/oakink2/*/gt_pose/*.mp4 ~/Downloads/
```

或用 Open OnDemand 文件浏览器下载。

**到这里你已经能看到 OakInk 样本的 pose 可视化结果。**

---

## 阶段 3：安装完整 CARI4D（才能出“模型”结果）

CARI4D 依赖很重（UniDepth / NLF / FoundationPose / SMPL-H / 权重等）。在已激活的 `cari4d` 环境里：

```bash
cd /scratch/$USER/PoseReconstruction/CARI4D

# 按官方 README（可能需较长时间，且部分包要编译）
pip install -r requirements.txt --no-build-isolation

# 额外子模块 / 权重（见 CARI4D/README.md）
# - UniDepth
# - VolumetricSMPL patch
# - NLF torchscript
# - FoundationPose weights
# - CoCoNet checkpoint (HuggingFace nvidia/CARI4D)
# - SMPL-H 模型文件（需官网申请）
```

然后还要按 `CARI4D/docs/custom_video.md` 为 OakInk 视频准备：
1. 人/物 mask（SAM3）
2. 物体 mesh（Hunyuan3D）
3. 2D 关键点（Sapiens/OpenPose）

再跑 `oakink2_cari4d/run_cari4d_oakink2.sh`。

> 阶段 3 往往需要数小时到数天（下载权重、装依赖、预处理）。  
> **先完成阶段 0–2**，确认环境与数据通路正常，再继续阶段 3。

---

## 可选：自己装 Miniconda（不推荐，除非 module 不可用）

若坚持用 Miniconda，请装在 scratch：

```bash
cd /scratch/$USER
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh
bash Miniconda3-latest-Linux-x86_64.sh -b -p /scratch/$USER/miniconda3
source /scratch/$USER/miniconda3/etc/profile.d/conda.sh
conda create -y -p /scratch/$USER/envs/cari4d python=3.10
source activate /scratch/$USER/envs/cari4d
```

官方更推荐 **Apptainer overlay + Miniforge**（省 inode），见：  
https://services.rt.nyu.edu/docs/hpc/containers/apptainer_with_conda/

---

## 常用排错

| 现象 | 处理 |
|------|------|
| Invalid account | 试 `users` 或问组里要完整 account |
| home 磁盘满 | 包缓存/环境必须在 `/scratch` |
| login 上 `nvidia-smi` 失败 | 正常；先 `srun` 进 GPU 节点 |
| pip 很慢 | 用计算节点 + 稳定网络；可换清华/官方镜像 |
| 想下次继续 | `srun ...` 后再 `source activate /scratch/$USER/envs/cari4d` |

---

## 你现在立刻该做的（复制粘贴）

1. 登录 HPC  
2. `cd /scratch/$USER && git clone https://github.com/ms15941-web/PoseReconstruction.git`  
3. `srun --account=cfg3 --partition=c12m85-a100-1 --gres=gpu:1 --cpus-per-task=8 --mem=64G --time=4:00:00 --pty /bin/bash`  
4. 按阶段 1.2–1.3 建环境  
5. 按阶段 2 出 GT 视频并用 `scp` 拉回本地观看  

做完阶段 1 后，把下面三条命令的输出贴给我，我带你做阶段 2/3：

```bash
hostname
nvidia-smi -L
which python; python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```
