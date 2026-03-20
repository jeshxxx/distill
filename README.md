# FastVideo T2V 1.3B DMD — `mpirun` 启动

上游 [FastVideo](https://github.com/hao-ai-lab/FastVideo) 的 `distill_dmd_t2v_1.3B.slurm` 使用 `srun torchrun`。本目录提供等价环境变量注入，用 **`mpirun` 一进程一卡** 启动同一入口：`fastvideo/training/wan_distillation_pipeline.py`。

## 新机器一键准备（推荐）

在已包含本仓库的机器上执行（会克隆 FastVideo、创建虚拟环境、`pip install -e .`、下载 Wan-Syn 数据集，并生成 `source` 用的环境脚本）：

```bash
cd /path/to/distill
chmod +x scripts/setup_new_machine.sh
./scripts/setup_new_machine.sh
# 自定义工作目录：
#   WORK_ROOT=/data/video-dmd ./scripts/setup_new_machine.sh
# 仅装环境与代码、不下载数据（体积大）：
#   ./scripts/setup_new_machine.sh --skip-dataset
# 尝试编译安装 flash-attn（耗时长，需匹配 CUDA）：
#   ./scripts/setup_new_machine.sh --with-flash-attn
```

完成后按脚本末尾提示：

```bash
source ~/work/video-dmd-distill/fastvideo_dmd_env.sh   # 路径随 WORK_ROOT 而变
cd "$FASTVIDEO_ROOT"
/path/to/distill/scripts/run_wan_t2v_1.3b_dmd_mpi.sh
```

Linux 上若尚未安装 MPI / 基础编译工具，脚本头部注释列出了常见的 `apt` 包名，需自行用 `sudo` 安装。

## 依赖

- 已安装的 FastVideo 仓库（含 `fastvideo/training/wan_distillation_pipeline.py`）
- Open MPI（或 MPICH / Intel MPI，需暴露 `OMPI_COMM_WORLD_*` 或 `PMI_*` 等 rank 变量）
- PyTorch + NCCL，单机 8×GPU 可见

## 下载蒸馏用合成 latent 数据集

数据集与上游一致：`FastVideo/Wan-Syn_77x448x832_600k`（体积较大，需预留磁盘与带宽）。

```bash
pip install huggingface_hub

# 默认下载到 ./data/Wan-Syn_77x448x832_600k（相对当前工作目录）
./scripts/download_wan_syn_dataset.sh

# 或指定目录
./scripts/download_wan_syn_dataset.sh /data/Wan-Syn_77x448x832_600k

# 也可直接调用 Python
python3 scripts/download_wan_syn_dataset.py --output-dir /data/Wan-Syn_77x448x832_600k
```

下载完成后将 `DATA_DIR` 指到该目录。若仓库需登录，先 `huggingface-cli login` 或设置环境变量 `HF_TOKEN`。

## 单机 8×H100

在 **FastVideo 仓库根目录**：

```bash
export FASTVIDEO_ROOT=/path/to/FastVideo   # 若不在 repo 根下执行则需设置
export DATA_DIR=/path/to/Wan-Syn_77x448x832_600k
export VALIDATION_DATASET_FILE=/path/to/FastVideo/examples/distill/Wan2.1-T2V/Wan-Syn-Data-480P/validation_64.json

/path/to/distill/scripts/run_wan_t2v_1.3b_dmd_mpi.sh
```

说明：

- 上游示例为 **64 卡**（`--num_gpus 64`、`--hsdp_replicate_dim 64`）。本脚本默认 **8 卡**，已改为 `--num_gpus 8`、`--hsdp_replicate_dim 8`。
- 默认 `GRADIENT_ACCUMULATION_STEPS=8`，在 `train_batch_size=1` 时整体约相当于 **每 optimizer step 聚合 8×8=64 个 per-rank micro-batch** 的量级（若仍 OOM 可再减小 `NUM_GPUS` 或 accum，并相应加长训练）。
- `scripts/mpi_to_torch_dist_env.sh` 负责：`RANK` / `WORLD_SIZE` / `LOCAL_RANK` / `MASTER_ADDR` / `MASTER_PORT`，以满足 `fastvideo.distributed` 里 `init_process_group(..., init_method="env://")`。

## 多机（可选）

在 **rank0 可解析的地址** 上设置 `MASTER_ADDR`，所有节点相同 `MASTER_PORT`，并用 hostfile 或 `-host` 启动总进程数 = 全局 GPU 数；同时将脚本中 `NUM_GPUS` 改为总 rank 数，并把 `parallel_args` 里 `--num_gpus` 与 `--hsdp_replicate_dim` 改成该值（与上游 slurm 思路一致）。

## 与上游差异一览

| 项 | 上游 slurm（64 GPU） | 本脚本（默认 8 GPU） |
|----|----------------------|----------------------|
| 启动 | `srun torchrun ...` | `mpirun` + env 包装 |
| `--num_gpus` / `--hsdp_replicate_dim` | 64 | 8 |
| `gradient_accumulation_steps` | 1 | 8（可调） |

VSA 版蒸馏请在上游 `distill_dmd_VSA_t2v_1.3B.slurm` 基础上自行拷贝参数块，并设 `FASTVIDEO_ATTENTION_BACKEND=VIDEO_SPARSE_ATTN` 与 `--VSA_sparsity`；启动方式仍可沿用本仓库的 `mpirun` + `mpi_to_torch_dist_env.sh`。
