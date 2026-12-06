#!/bin/sh
# Reproduce everything from cached inputs. Cached and NOT re-run here: sarvam/ (paid Saaras v4 jobs, ~INR 468; delete a file to re-run it via sarvam_hint.py), extras.json (Metabase query, extras.py).
# Python: PY has numpy/rapidfuzz/indic_transliteration/google-auth (scorer + decode); TW has onnxruntime + torch(cpu) (IndicConformer encoder). CPU only: no GPU used, so no ~/gpu.lock needed.
cd ~/oc/fable/hint-20261204 || exit 1
PY=$HOME/oc/stt-compare/venv2/bin/python; TW=$HOME/services/eta-indic-twin/venv/bin/python
$PY prep.py && $PY prep_extra.py || exit 1
$PY test_hint.py || exit 1
$TW encode.py                                        # per-window CTC log-probs -> ctc/<uid>.npz (skips existing)
CONSULTS=consults_extra.json $TW encode.py
$PY decode.py 4                                      # B, B0, C_/D_ x {1.5,3,5,8}  -> out/<arm>/<uid>.txt (skips existing)
CONSULTS=consults_extra.json $PY decode.py 2 B B0 C_3.0
$PY score_hint.py > logs/score.log                   # -> results.json
$PY make_md.py                                       # -> RESULTS.md tables
