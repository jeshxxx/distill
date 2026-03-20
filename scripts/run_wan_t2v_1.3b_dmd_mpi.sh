#!/usr/bin/env bash
# FastVideo Wan2.1 T2V 1.3B DMD distillation — single-node launcher via mpirun
# (replaces torchrun / srun torchrun from upstream slurm examples).
#
# Prereqs:
#   1) Clone FastVideo: https://github.com/hao-ai-lab/FastVideo
#   2) Install deps per FastVideo README; set HF cache / WAN weights as needed.
#   3) From the FastVideo repo root, run this script with an absolute path, e.g.:
#        /path/to/distill/scripts/run_wan_t2v_1.3b_dmd_mpi.sh
#
# Reference upstream: examples/distill/Wan2.1-T2V/Wan-Syn-Data-480P/distill_dmd_t2v_1.3B.slurm
# That example uses 8 nodes x 8 GPUs = 64 ranks. Here: 1 node x 8 GPUs = 8 ranks.
# To keep similar global batch to their setup (64), use gradient_accumulation_steps=8
# with train_batch_size=1 per rank (8 * 8 = 64). Adjust if you OOM.

set -euo pipefail

NUM_GPUS="${NUM_GPUS:-8}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MPI_ENV_WRAPPER="${SCRIPT_DIR}/mpi_to_torch_dist_env.sh"

if [[ ! -f "${MPI_ENV_WRAPPER}" ]]; then
  echo "Missing ${MPI_ENV_WRAPPER}" >&2
  exit 1
fi

# Repo root: FastVideo root (directory that contains fastvideo/)
if [[ -n "${FASTVIDEO_ROOT:-}" ]]; then
  REPO_ROOT="${FASTVIDEO_ROOT}"
elif [[ -f "$(pwd)/fastvideo/training/wan_distillation_pipeline.py" ]]; then
  REPO_ROOT="$(pwd)"
else
  echo "Run from FastVideo repo root, or export FASTVIDEO_ROOT=/path/to/FastVideo" >&2
  exit 1
fi

cd "${REPO_ROOT}"

export MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
export MASTER_PORT="${MASTER_PORT:-29500}"

# --- paths (override via env) ---
MODEL_PATH="${MODEL_PATH:-Wan-AI/Wan2.1-T2V-1.3B-Diffusers}"
REAL_SCORE_MODEL_PATH="${REAL_SCORE_MODEL_PATH:-$MODEL_PATH}"
FAKE_SCORE_MODEL_PATH="${FAKE_SCORE_MODEL_PATH:-$MODEL_PATH}"
DATA_DIR="${DATA_DIR:?Set DATA_DIR to Wan-Syn latent dataset path}"
VALIDATION_DATASET_FILE="${VALIDATION_DATASET_FILE:?Set VALIDATION_DATASET_FILE (e.g. validation_64.json)}"
OUTPUT_DIR="${OUTPUT_DIR:-checkpoints/wan_t2v_dmd_1.3b}"

export NCCL_P2P_DISABLE="${NCCL_P2P_DISABLE:-1}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
export FASTVIDEO_ATTENTION_BACKEND="${FASTVIDEO_ATTENTION_BACKEND:-FLASH_ATTN}"

training_args=(
  --tracker_project_name wan_t2v_distill_dmd_mpi
  --output_dir "$OUTPUT_DIR"
  --max_train_steps 4000
  --train_batch_size 1
  --train_sp_batch_size 1
  --gradient_accumulation_steps "${GRADIENT_ACCUMULATION_STEPS:-8}"
  --num_latent_t 21
  --num_height 480
  --num_width 832
  --num_frames 81
  --enable_gradient_checkpointing_type "full"
)

# Single-node 8 GPUs: world size 8 (was 64 in upstream multi-node slurm)
parallel_args=(
  --num_gpus "${NUM_GPUS}"
  --sp_size 1
  --tp_size 1
  --hsdp_replicate_dim "${NUM_GPUS}"
  --hsdp_shard_dim 1
)

model_args=(
  --model_path "$MODEL_PATH"
  --pretrained_model_name_or_path "$MODEL_PATH"
  --real_score_model_path "$REAL_SCORE_MODEL_PATH"
  --fake_score_model_path "$FAKE_SCORE_MODEL_PATH"
)

dataset_args=(
  --data_path "$DATA_DIR"
  --dataloader_num_workers 4
)

validation_args=(
  --log_validation
  --validation_dataset_file "$VALIDATION_DATASET_FILE"
  --validation_steps 200
  --validation_sampling_steps "3"
  --validation_guidance_scale "6.0"
)

optimizer_args=(
  --learning_rate "${LEARNING_RATE:-2e-6}"
  --mixed_precision "bf16"
  --training_state_checkpointing_steps 500
  --weight_only_checkpointing_steps 500
  --weight_decay 0.01
  --max_grad_norm 1.0
)

miscellaneous_args=(
  --inference_mode False
  --checkpoints_total_limit 3
  --training_cfg_rate 0.0
  --dit_precision "fp32"
  --ema_start_step 0
  --flow_shift 8
  --seed 1000
)

dmd_args=(
  --dmd_denoising_steps '1000,757,522'
  --min_timestep_ratio 0.02
  --max_timestep_ratio 0.98
  --generator_update_interval 5
  --real_score_guidance_scale 3.5
)

# mpirun: one rank per GPU; wrapper sets RANK/WORLD_SIZE/LOCAL_RANK for PyTorch NCCL.
# --bind-to none: avoid Open MPI CPU binding fighting with CUDA worker threads.
mpirun -np "${NUM_GPUS}" \
  --bind-to none \
  -x MASTER_ADDR \
  -x MASTER_PORT \
  -x NCCL_P2P_DISABLE \
  -x TOKENIZERS_PARALLELISM \
  -x FASTVIDEO_ATTENTION_BACKEND \
  -x WANDB_MODE \
  -x WANDB_BASE_URL \
  -x HF_HOME \
  -x HF_HUB_CACHE \
  -x TRANSFORMERS_CACHE \
  -x CUDA_VISIBLE_DEVICES \
  bash "${MPI_ENV_WRAPPER}" \
  python fastvideo/training/wan_distillation_pipeline.py \
  "${parallel_args[@]}" \
  "${model_args[@]}" \
  "${dataset_args[@]}" \
  "${training_args[@]}" \
  "${optimizer_args[@]}" \
  "${validation_args[@]}" \
  "${miscellaneous_args[@]}" \
  "${dmd_args[@]}"
