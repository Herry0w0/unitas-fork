#!/usr/bin/env bash
# Fine-tune UNITAS (unitas_mixed_315314.pt) on Galbot G1 grasp_unitas (all 21 episodes, 2 GPUs).
# Usage:
#   bash scripts/train_galbot_2gpu.sh [output_dir] [extra_train_args...]
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV="/mnt/data3/jiangxirui/uv_envs/unitas"
CONFIG="${REPO_ROOT}/configs/train/galbot.yaml"
FLORENCE_DIR="/mnt/data3/jiangxirui/models/pretrained/Florence-2-large"
INIT_CKPT="/mnt/data3/jiangxirui/models/pretrained/unitas/unitas_mixed_315314.pt"
OUTPUT_DIR="${1:-/mnt/data3/jiangxirui/train_outputs/unitas_galbot_grasp}"
shift || true

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-2,3}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export TOKENIZERS_PARALLELISM=false
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"

cd "${REPO_ROOT}"
exec "${VENV}/bin/torchrun" \
  --standalone \
  --nproc_per_node=2 \
  train.py \
  --config "${CONFIG}" \
  --florence-dir "${FLORENCE_DIR}" \
  --init "${INIT_CKPT}" \
  --output "${OUTPUT_DIR}" \
  "$@"
