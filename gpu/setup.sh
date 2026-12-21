#!/bin/bash
# Run once on a fresh 24 GB+ CUDA box (Ubuntu), from the repo root.
#   gpu/setup.sh            VoxCPM2 only
#   gpu/setup.sh --bakeoff  also Qwen3-TTS and ZONOS3-Mini, each in its own env
set -euo pipefail
cd "$(dirname "$0")/.."
VOXCPM_COMMIT=300e4260b509066151d623dc9c0aa922cf82232b
nvidia-smi --query-gpu=name,memory.total --format=csv
SUDO=$([ "$(id -u)" = 0 ] || echo sudo)
command -v ffmpeg >/dev/null || { $SUDO apt-get update -q && $SUDO apt-get install -yq ffmpeg git; }
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"

[ -d VoxCPM ] || git clone https://github.com/OpenBMB/VoxCPM.git
git -C VoxCPM checkout -q "$VOXCPM_COMMIT"
# The repo's own lock file, so versions match what upstream tested.
UV_PROJECT_ENVIRONMENT="$PWD/.venv" uv sync --frozen --project VoxCPM -p 3.11
uv pip install -p .venv tensorboardX tensorboard
.venv/bin/python -c "import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.cuda.get_device_name())"
.venv/bin/hf download openbmb/VoxCPM2 --local-dir models/VoxCPM2

if [ "${1:-}" = --bakeoff ]; then
  [ -d .venv-qwen ] || uv venv -p 3.12 .venv-qwen
  uv pip install -p .venv-qwen qwen-tts soundfile
  [ -d .venv-zonos ] || uv venv -p 3.12 .venv-zonos
  uv pip install -p .venv-zonos "git+https://github.com/huggingface/transformers" \
    zyphra-textnorm torch torchaudio accelerate soundfile librosa
fi
echo "setup done"
