#!/usr/bin/env bash
# Set up vLLM on a fresh RunPod GPU pod (Ubuntu template). Safe to run again.
# Usage: bash setup.sh
set -euo pipefail

PROJECT_DIR="$HOME/vllm-001"
PYTHON_VERSION="3.14"
MARKER="# vllm-001 cache paths"

# Stop early on a machine without an NVIDIA GPU, such as the laptop.
if ! command -v nvidia-smi >/dev/null; then
  echo "nvidia-smi not found: run this on the GPU pod." >&2
  exit 1
fi
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

echo "==> Moving caches off the global volume"
# /workspace can't set file permissions, which breaks uv.
# These go at the end of .bashrc so they override RunPod's defaults.
if ! grep -qF "$MARKER" "$HOME/.bashrc" 2>/dev/null; then
  cat >> "$HOME/.bashrc" <<RC

$MARKER
export UV_CACHE_DIR="$HOME/.cache/uv"
export PIP_CACHE_DIR="$HOME/.cache/pip"
export HF_HOME="$HOME/.cache/huggingface"
RC
fi
# Set them for this script too, because it doesn't read .bashrc.
export UV_CACHE_DIR="$HOME/.cache/uv"
export PIP_CACHE_DIR="$HOME/.cache/pip"
export HF_HOME="$HOME/.cache/huggingface"

echo "==> Checking tools"
if ! command -v tmux >/dev/null || ! command -v curl >/dev/null; then
  apt-get update
  apt-get install -y tmux curl
fi
export PATH="$HOME/.local/bin:$PATH"
if ! command -v uv >/dev/null; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi

echo "==> Installing vLLM"
mkdir -p "$PROJECT_DIR"
cd "$PROJECT_DIR"
if [ ! -x .venv/bin/python ]; then
  uv venv --python "$PYTHON_VERSION" --seed
fi
source .venv/bin/activate
uv pip install vllm --torch-backend=auto
vllm download-kernels

echo "==> Checking the install"
python - <<'PY'
import sys
import torch, vllm
print("vLLM", vllm.__version__, "| PyTorch", torch.__version__)
if not torch.cuda.is_available():
    sys.exit("PyTorch can't see the GPU")
print("GPU:", torch.cuda.get_device_name(0))
PY

cat <<DONE

Done. Start the server with:
  tmux new -s vllm
  source $PROJECT_DIR/.venv/bin/activate
  vllm serve Qwen/Qwen3-0.6B --host 127.0.0.1 --max-model-len 8192
DONE
