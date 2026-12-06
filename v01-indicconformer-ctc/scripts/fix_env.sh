. ~/oc/fable/sttft-v2-20261205/venv/bin/activate
uv pip uninstall ai4bharat-transliteration fairseq tensorflow tensorflow-addons tf2crf keras 2>&1 | tail -2
uv pip install "omegaconf==2.3.0" "hydra-core==1.3.2" 2>&1 | tail -3
python -B -c "import nemo.collections.asr as a;print('NEMO_OK')" 2>&1 | tail -2
uv pip freeze > ~/oc/fable/sttft-v2-20261205/logs/env_t4_freeze.txt
