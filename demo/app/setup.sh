#!/usr/bin/env bash
# One-time setup for the pipeline explorer: a small CPU-only Python env in .venv-demo (no uv or GPU needed).
#   bash demo/app/setup.sh            # PYTHON=python3.12 bash demo/app/setup.sh to pick the interpreter
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=${PYTHON:-python3}
[ -d .venv-demo ] || "$PY" -m venv .venv-demo
.venv-demo/bin/pip install -q --upgrade pip
if [ "$(uname)" = "Linux" ]; then   # CPU wheels: the default Linux wheel pulls in ~3 GB of CUDA libraries
  .venv-demo/bin/pip install -q torch torchvision --index-url https://download.pytorch.org/whl/cpu
else
  .venv-demo/bin/pip install -q torch torchvision
fi
.venv-demo/bin/pip install -q numpy opencv-python-headless pandas pyarrow huggingface_hub scikit-learn
echo "Done. Next:"
echo "  .venv-demo/bin/python demo/app/build.py    # precompute the clips in demo/app/clips.json"
echo "  python3 demo/app/serve.py                  # open http://127.0.0.1:8000"
