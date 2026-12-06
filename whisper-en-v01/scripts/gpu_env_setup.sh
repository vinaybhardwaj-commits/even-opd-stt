#!/bin/bash
# runs ON the GPU node
set -e; export PYTHONDONTWRITEBYTECODE=1
(dpkg -s python3-dev libsndfile1 ffmpeg >/dev/null 2>&1 || (sudo apt-get update -qq && sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq python3-dev python3.10-dev build-essential libsndfile1 ffmpeg) >/tmp/apt.log 2>&1)
cd ~/oc/fable/whisperft-20261206; mkdir -p logs
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH=$HOME/.local/bin:$PATH
[ -d venv ] || uv venv --python 3.10 venv
. venv/bin/activate
uv pip install "torch==2.5.1" "torchaudio==2.5.1" --index-url https://download.pytorch.org/whl/cu124
uv pip install "transformers==4.48.3" "accelerate==1.2.1" jiwer soundfile librosa rapidfuzz "numpy<2" sentencepiece protobuf safetensors
uv pip freeze > logs/env_gpu_freeze.txt
python -B -c "import torch,transformers;print(\"GPU_ENV_OK\",torch.__version__,transformers.__version__,torch.cuda.is_available(),torch.cuda.get_device_name(0),torch.cuda.get_device_properties(0).total_memory//2**30,\"GiB\")"
