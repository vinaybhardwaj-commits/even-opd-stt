#!/bin/bash
# Verify the HF -> ggml conversion path on the BASE turbo against the official ggml file (t4 CPU, nice).
set -x
cd ~/oc/fable/whisperft-20261206/ext; . ../venv/bin/activate; export PATH=$HOME/.local/bin:$PATH
if [ ! -x whisper.cpp/build/bin/whisper-cli ]; then (cd whisper.cpp && cmake -B build -DCMAKE_BUILD_TYPE=Release > ../../logs/wcpp_cmake.log 2>&1 && nice -n 10 cmake --build build -j4 --config Release > ../../logs/wcpp_build.log 2>&1); fi
ls whisper.cpp/build/bin | head -20
[ -s ggml-large-v3-turbo-official.bin ] || curl -L -s -o ggml-large-v3-turbo-official.bin https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-large-v3-turbo.bin
ls -la ggml-large-v3-turbo-official.bin
python -B - <<PY
from huggingface_hub import snapshot_download
p=snapshot_download("openai/whisper-large-v3-turbo",allow_patterns=["*.json","*.txt","model.safetensors"],local_dir="base_turbo")
print("downloaded",p)
PY
mkdir -p out_base; python -B whisper.cpp/models/convert-h5-to-ggml.py base_turbo whisper_openai out_base > ../logs/convert_base.log 2>&1; tail -2 ../logs/convert_base.log
ls -la out_base; sha256sum out_base/ggml-model.bin ggml-large-v3-turbo-official.bin
echo VERIFY_CONVERT_DONE
