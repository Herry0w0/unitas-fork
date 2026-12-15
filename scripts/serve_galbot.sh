#!/usr/bin/env bash
# Launch UNITAS FastAPI policy server for Galbot G1 (official depth-free mode by default).
# Defaults to 127.0.0.1:8000 for SSH port forwarding (`ssh -N -L 8000:127.0.0.1:8000 <server>`).
# Override bind address via HOST=0.0.0.0 if direct LAN access is needed.
# Usage:
#   bash scripts/serve_galbot.sh [checkpoint.pt] [port=8000] [gpu_id=2] [extra_server_args...]
set -euo pipefail

CHECKPOINT="${1:-/mnt/data3/jiangxirui/train_outputs/unitas_galbot_grasp/checkpoint-001200.pt}"
PORT="${2:-8000}"
GPU_ID="${3:-2}"
HOST="${HOST:-127.0.0.1}"
EXTRA_ARGS=("${@:4}")

VENV="/mnt/data3/jiangxirui/uv_envs/unitas"
FLORENCE_DIR="/mnt/data3/jiangxirui/models/pretrained/Florence-2-large"

export CUDA_VISIBLE_DEVICES="${GPU_ID}"
exec "${VENV}/bin/python" -m unitas.inference.server \
  --domain galbot \
  --checkpoint "${CHECKPOINT}" \
  --florence-dir "${FLORENCE_DIR}" \
  --device cuda:0 \
  --host "${HOST}" \
  --port "${PORT}" \
  "${EXTRA_ARGS[@]}"
