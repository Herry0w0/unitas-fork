#!/usr/bin/env bash
set -euo pipefail

# Launch UNITAS real-robot inference client on Galbot G1 (galbot_one_golf).
# Assumes the UNITAS FastAPI policy server is reachable at 127.0.0.1:8000 (e.g. via SSH tunnel:
#   ssh -N -L 8000:127.0.0.1:8000 <user>@<gpu-host>)
#
# Logging behavior:
#   - Output directory is controlled by a single parameter: --log-dir=<dir> (default: logs/)
#   - Filenames are auto-generated from launch config + mode + execution timestamp:
#       <log_dir>/unitas_galbot_<async|sync>_<FPS>hz[_<LOG_TAG>]_<live|dryrun|mock>_<YYYYMMDD_HHMMSS>.{jsonl,mcap}
#   - JSONL telemetry is recorded by default (--no-jsonl to disable).
#   - Foxglove MCAP recording is optional (--mcap to enable; foxglove .so loads strictly after SDK init).
#
# Usage:
#   # 1. Dry-run verification on real robot (real cameras/TF/IK/server; NO motor movement):
#   bash scripts/launch_galbot_client.sh --dry-run --duration=10
#
#   # 2. Live 30 Hz async closed-loop execution (auto start-pose reset + ENTER confirmation):
#   bash scripts/launch_galbot_client.sh --duration=120
#
#   # 3. Live execution with Foxglove MCAP recording & custom instruction:
#   bash scripts/launch_galbot_client.sh --mcap --instruction="grasp the package" --duration=120
#
#   # 4. Sync receding-horizon mode (execute 15 steps at 15 Hz, then fetch next chunk):
#   bash scripts/launch_galbot_client.sh --sync --duration=60
#
#   # 5. Offline mock robot test against live server (no GalbotSDK needed):
#   bash scripts/launch_galbot_client.sh --mock --duration=5

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

# 1. Resolve Python 3.10+ interpreter (prefer PYTHON_ENV_BIN, then local lerobot_cpu, then PATH).
if [[ -n "${PYTHON_ENV_BIN:-}" ]]; then
  PYTHON_BIN="${PYTHON_ENV_BIN}/python"
elif [[ -x "/home/galbot/miniforge3/envs/lerobot_cpu/bin/python" ]]; then
  PYTHON_BIN="/home/galbot/miniforge3/envs/lerobot_cpu/bin/python"
elif command -v python3.12 >/dev/null 2>&1; then
  PYTHON_BIN="$(command -v python3.12)"
elif command -v python3 >/dev/null 2>&1; then
  PYTHON_BIN="$(command -v python3)"
elif command -v python >/dev/null 2>&1; then
  PYTHON_BIN="$(command -v python)"
else
  echo "[ERROR] No Python 3.10+ interpreter found. Set PYTHON_ENV_BIN=/path/to/env/bin." >&2
  exit 1
fi

# 2. Resolve GalbotSDK native + Python library directory.
ARCH="$(uname -m)"
if [[ -z "${GALBOT_SDK_LIB:-}" ]]; then
  if [[ -d "/data/galbot/lib" ]]; then
    GALBOT_SDK_LIB="/data/galbot/lib"
  elif [[ -d "${REPO_ROOT}/../GalbotSDK/galbot_sdk/linux-${ARCH}-gcc940/lib" ]]; then
    GALBOT_SDK_LIB="$(cd "${REPO_ROOT}/../GalbotSDK/galbot_sdk/linux-${ARCH}-gcc940/lib" && pwd)"
  fi
fi

if [[ -n "${GALBOT_SDK_LIB:-}" ]]; then
  export LD_LIBRARY_PATH="${GALBOT_SDK_LIB}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
  SDK_PY_PATHS="${GALBOT_SDK_LIB}"
  if [[ -d "${GALBOT_SDK_LIB}/python" ]]; then
    SDK_PY_PATHS="${GALBOT_SDK_LIB}/python:${SDK_PY_PATHS}"
  fi
  export PYTHONPATH="${REPO_ROOT}/src:${SDK_PY_PATHS}${PYTHONPATH:+:${PYTHONPATH}}"
else
  echo "[WARN] GALBOT_SDK_LIB not auto-detected; relying on existing PYTHONPATH / LD_LIBRARY_PATH." >&2
  export PYTHONPATH="${REPO_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"
fi

export PYTHONDONTWRITEBYTECODE=1
export PYTHONFAULTHANDLER="${PYTHONFAULTHANDLER:-1}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"

# 3. Default inference, control, and logging configuration (override via env vars or CLI flags).
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8000}"
INSTRUCTION="${INSTRUCTION:-grasp the package on the table with the right arm}"
HEAD_CAMERA="${HEAD_CAMERA:-left}"
EXECUTION_MODE="${EXECUTION_MODE:-async}"
FPS="${FPS:-30}"
REFETCH_BELOW_TICKS="${REFETCH_BELOW_TICKS:-16}"
MIN_EXEC_TICKS_BEFORE_REFETCH="${MIN_EXEC_TICKS_BEFORE_REFETCH:-14}"
BLEND_TICKS="${BLEND_TICKS:-4}"
SYNC_EXECUTE_STEPS="${SYNC_EXECUTE_STEPS:-15}"

LOG_DIR="${LOG_DIR:-${REPO_ROOT}/logs}"
LOG_NAME_PREFIX_EXPLICIT=""
LOG_ADD_TIMESTAMP="${LOG_ADD_TIMESTAMP:-true}"
RECORD_JSONL="${RECORD_JSONL:-true}"
RECORD_MCAP="${RECORD_MCAP:-false}"
MCAP_IMAGE_MODE="${MCAP_IMAGE_MODE:-raw}"

# 4. Parse convenience flags cleanly so banner & auto-naming stay in sync with overrides.
EXTRA_ARGS=()
while [[ $# -gt 0 ]]; do
  arg="$1"
  shift
  case "${arg}" in
    --async)
      EXECUTION_MODE="async"
      ;;
    --sync)
      EXECUTION_MODE="sync"
      ;;
    --host=*)
      HOST="${arg#--host=}"
      ;;
    --host)
      [[ $# -gt 0 ]] || { echo "[ERROR] --host requires a value" >&2; exit 2; }
      HOST="$1"; shift
      ;;
    --port=*)
      PORT="${arg#--port=}"
      ;;
    --port)
      [[ $# -gt 0 ]] || { echo "[ERROR] --port requires a value" >&2; exit 2; }
      PORT="$1"; shift
      ;;
    --instruction=*)
      INSTRUCTION="${arg#--instruction=}"
      ;;
    --instruction)
      [[ $# -gt 0 ]] || { echo "[ERROR] --instruction requires a value" >&2; exit 2; }
      INSTRUCTION="$1"; shift
      ;;
    --head-camera=*)
      HEAD_CAMERA="${arg#--head-camera=}"
      ;;
    --head-camera)
      [[ $# -gt 0 ]] || { echo "[ERROR] --head-camera requires a value" >&2; exit 2; }
      HEAD_CAMERA="$1"; shift
      ;;
    --fps=*)
      FPS="${arg#--fps=}"
      ;;
    --fps)
      [[ $# -gt 0 ]] || { echo "[ERROR] --fps requires a value" >&2; exit 2; }
      FPS="$1"; shift
      ;;
    --mcap|--record-mcap)
      RECORD_MCAP="true"
      ;;
    --no-mcap)
      RECORD_MCAP="false"
      ;;
    --no-jsonl)
      RECORD_JSONL="false"
      ;;
    --no-log-timestamp)
      LOG_ADD_TIMESTAMP="false"
      ;;
    --log-dir=*)
      LOG_DIR="${arg#--log-dir=}"
      ;;
    --log-dir)
      [[ $# -gt 0 ]] || { echo "[ERROR] --log-dir requires a value" >&2; exit 2; }
      LOG_DIR="$1"; shift
      ;;
    --log-name-prefix=*)
      LOG_NAME_PREFIX_EXPLICIT="${arg#--log-name-prefix=}"
      ;;
    --log-name-prefix)
      [[ $# -gt 0 ]] || { echo "[ERROR] --log-name-prefix requires a value" >&2; exit 2; }
      LOG_NAME_PREFIX_EXPLICIT="$1"; shift
      ;;
    --mcap-image-mode=*)
      MCAP_IMAGE_MODE="${arg#--mcap-image-mode=}"
      ;;
    --mcap-image-mode)
      [[ $# -gt 0 ]] || { echo "[ERROR] --mcap-image-mode requires a value" >&2; exit 2; }
      MCAP_IMAGE_MODE="$1"; shift
      ;;
    *)
      EXTRA_ARGS+=("${arg}")
      ;;
  esac
done

if [[ -n "${LOG_NAME_PREFIX_EXPLICIT}" ]]; then
  LOG_NAME_PREFIX="${LOG_NAME_PREFIX_EXPLICIT}"
else
  LOG_NAME_PREFIX="${LOG_NAME_PREFIX:-unitas_galbot_${EXECUTION_MODE}_${FPS}hz${LOG_TAG:+_${LOG_TAG}}}"
fi

CMD=(
  "${PYTHON_BIN}" -B "${REPO_ROOT}/scripts/run_galbot_client.py"
  --host "${HOST}"
  --port "${PORT}"
  --instruction "${INSTRUCTION}"
  --head-camera "${HEAD_CAMERA}"
  "--${EXECUTION_MODE}"
  --fps "${FPS}"
  --refetch-below-ticks "${REFETCH_BELOW_TICKS}"
  --min-exec-ticks-before-refetch "${MIN_EXEC_TICKS_BEFORE_REFETCH}"
  --blend-ticks "${BLEND_TICKS}"
  --sync-execute-steps "${SYNC_EXECUTE_STEPS}"
  --log-dir "${LOG_DIR}"
  --log-name-prefix "${LOG_NAME_PREFIX}"
  --mcap-image-mode "${MCAP_IMAGE_MODE}"
)

if [[ "${LOG_ADD_TIMESTAMP}" == "false" ]]; then
  CMD+=(--no-log-timestamp)
fi
if [[ "${RECORD_JSONL}" == "false" ]]; then
  CMD+=(--no-jsonl)
fi
if [[ "${RECORD_MCAP}" == "true" ]]; then
  CMD+=(--mcap)
fi
if [[ ${#EXTRA_ARGS[@]} -gt 0 ]]; then
  CMD+=("${EXTRA_ARGS[@]}")
fi

echo "Launching Galbot G1 UNITAS remote inference client"
echo "  Python:         ${PYTHON_BIN}"
echo "  GalbotSDK lib:  ${GALBOT_SDK_LIB:-<unset>}"
echo "  Server:         http://${HOST}:${PORT} (mode=${EXECUTION_MODE}, fps=${FPS}Hz, head_cam=${HEAD_CAMERA})"
echo "  Instruction:    ${INSTRUCTION}"
echo "  Logging:        dir=${LOG_DIR:-<disabled>} prefix=${LOG_NAME_PREFIX} ts=${LOG_ADD_TIMESTAMP} jsonl=${RECORD_JSONL} mcap=${RECORD_MCAP}(${MCAP_IMAGE_MODE})"

exec "${CMD[@]}"
