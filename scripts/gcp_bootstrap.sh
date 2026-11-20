#!/usr/bin/env bash
# Run ONCE on a fresh GCP GPU VM, from the project folder:   bash scripts/gcp_bootstrap.sh
# Installs system tools and uv, builds .venv from uv.lock (PyTorch CUDA build, no TensorFlow), runs setup.sh, checks the GPU.
set -euo pipefail
cd "$(dirname "$0")/.."

sudo apt-get update -qq
sudo apt-get install -y -qq ffmpeg tmux wget unzip git htop

nvidia-smi >/dev/null 2>&1 || { echo "No NVIDIA driver found. Use a Deep Learning VM image or install the driver first."; exit 1; }

# uv: installs to ~/.local/bin and adds it to PATH for future shells
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"

# Python version comes from .python-version (uv downloads it if the VM lacks it); packages from uv.lock.
uv sync --locked                             # Linux torch wheels from PyPI include CUDA

uv run python - <<'EOF'
import torch
assert torch.cuda.is_available(), "PyTorch cannot see the GPU (driver too old for this torch's CUDA build?)"
print("torch", torch.__version__, "| GPU:", torch.cuda.get_device_name(0))
EOF

bash setup.sh
echo
echo "Ready. Start a tmux session (tmux new -s cw), then: uv run scripts/smoke_test.py"
