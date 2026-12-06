#!/bin/bash
set -e; export PYTHONDONTWRITEBYTECODE=1; cd ~/oc/fable/sttft-v2-20261205
uv venv --python 3.10 venv_xlit; . venv_xlit/bin/activate
uv pip install "torch==2.5.1" --index-url https://download.pytorch.org/whl/cpu
uv pip install "ai4bharat-transliteration==1.1.3" "tensorflow-cpu==2.15.1" "keras==2.15.0" "tensorflow-addons==0.23.0" "numpy<2" || echo XLIT_INSTALL_FAIL
uv pip freeze > logs/env_xlit_freeze.txt; echo XLIT_ENV_DONE
