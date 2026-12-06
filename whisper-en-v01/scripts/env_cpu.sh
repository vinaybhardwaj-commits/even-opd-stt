set -e; export PATH=$HOME/.local/bin:$PATH; cd ~/oc/fable/whisperft-20261206
[ -d venv ] || uv venv --python 3.10 venv
. venv/bin/activate
uv pip install "torch==2.5.1" "torchaudio==2.5.1" --index-url https://download.pytorch.org/whl/cpu
uv pip install "transformers==4.48.3" "accelerate==1.2.1" jiwer soundfile librosa rapidfuzz "numpy<2" "datasets==3.2.0" sentencepiece protobuf
python -B -c "import torch,transformers,jiwer;print(\"CPU_ENV_OK\",torch.__version__,transformers.__version__)"
