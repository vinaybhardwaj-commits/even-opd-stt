#!/bin/bash
# runs ON the GPU node
set -e; export PYTHONDONTWRITEBYTECODE=1; (dpkg -s python3-dev libsndfile1 ffmpeg >/dev/null 2>&1 || (sudo apt-get update -qq && sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq python3-dev python3.10-dev build-essential libsndfile1 ffmpeg) >/tmp/apt.log 2>&1); W=~/oc/fable/sttft-v2-20261205; mkdir -p $W/logs; cd $W
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh; export PATH=$HOME/.local/bin:$PATH
[ -d venv ] || uv venv --python 3.10 venv
. venv/bin/activate
uv pip install "torch==2.5.1" "torchaudio==2.5.1" --index-url https://download.pytorch.org/whl/cu124
uv pip install "nemo_toolkit[asr]==2.2.1" "transformers==4.48.3" "onnxruntime==1.20.1" "onnx==1.17.0" rapidfuzz soundfile librosa "numpy<2" "omegaconf==2.3.0" "hydra-core==1.3.2"
uv pip freeze > logs/env_gpu_freeze.txt; python -B -c "import torch,nemo.collections.asr;print('GPU_ENV_OK',torch.cuda.is_available(),torch.cuda.get_device_name(0))"
