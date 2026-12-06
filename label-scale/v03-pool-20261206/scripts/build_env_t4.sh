#!/bin/bash
# CPU env on t4 for tests/smoke; GPU node builds its own with build_env_gpu.sh
set -e
export PYTHONDONTWRITEBYTECODE=1
cd ~/oc/fable/sttft-v3-20261205
uv venv --python 3.10 venv
. venv/bin/activate
uv pip install "torch==2.5.1" "torchaudio==2.5.1" --index-url https://download.pytorch.org/whl/cpu
uv pip install "nemo_toolkit[asr]==2.2.1" "transformers==4.48.3" "onnxruntime==1.20.1" "onnx==1.17.0" rapidfuzz soundfile librosa "numpy<2"
uv pip install aksharamukha || echo AKSHARA_FAIL
uv pip install ai4bharat-transliteration || echo INDICXLIT_FAIL
uv pip freeze > logs/env_t4_freeze.txt
echo ENV_DONE
