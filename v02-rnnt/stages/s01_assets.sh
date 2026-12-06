. $HOME/oc/fable/sttft-v3-20261205/stages/env.sh
V2=$HOME/oc/fable/sttft-v2-20261205; V1=$HOME/oc/fable/sttft-20261205
mkdir -p data
# symlinks to the shared read-only v0.1 assets (base model, held-out decode audio, public speech, lexicon, hints)
for f in base control_pool.json decode_audio decode_segs.jsonl eta_number_words.py hints.json lexicon_v1.json public.jsonl public_audio; do [ -e data/$f ] || [ -L data/$f ] || ln -s $V1/data/$f data/$f; done
[ -e data/index_v2.jsonl ] || cp $V2/data/index.jsonl data/index_v2.jsonl
# derived tables that grow: copied (never edit v0.1 files)
for f in xlit_cache.jsonl xlit_top3.jsonl form_table.json windows.jsonl windows_hints.json neon_raw.jsonl window_decisions_v1.jsonl dev_clin.json; do [ -s data/$f ] || cp $V2/data/$f data/$f; done
[ -s data/windows_v2.jsonl ] || cp $V2/data/windows.jsonl data/windows_v2.jsonl
[ -s data/windows_hints_v2.json ] || cp $V2/data/windows_hints.json data/windows_hints_v2.json
[ -s data/neon_raw_v2.jsonl ] || cp $V2/data/neon_raw.jsonl data/neon_raw_v2.jsonl
[ -s data/neon_spend_v2.jsonl ] || cp $V2/data/neon_spend.jsonl data/neon_spend_v2.jsonl
[ -d data/win_audio ] || mkdir -p data/win_audio
mkdir -p data/audio labels_v3
ls -la data | head -40; $PY -c "import torch,nemo;print('env ok',torch.__version__)"
