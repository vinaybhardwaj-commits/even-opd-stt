. $HOME/oc/fable/sttft-v3-20261205/stages/env.sh
ensure_vm; . state/gpu.env; R=oc/fable/sttft-v3-20261205
gssh "mkdir -p ~/$R/{scripts,data,logs,work}; cd ~/$R; rm -f venv; find data -maxdepth 1 -type l -delete"
sed 's#oc/fable/sttft-20261205/#oc/fable/sttft-v3-20261205/#g; s#oc/fable/sttft-v2-20261205/#oc/fable/sttft-v3-20261205/#g' data/public.jsonl > data/public_for_gpu.jsonl
gsync scripts/ $GPU_USER@$GPU_HOST:$R/scripts/ || exit 1
gsync data/base data/audio data/public_audio data/utts.jsonl data/hints.json data/dev_clin.json data/xlit_cache.jsonl data/lexicon_v1.json data/index.jsonl data/control_pool.json data/eta_number_words.py data/decode_audio data/decode_segs.jsonl $GPU_USER@$GPU_HOST:$R/data/ || exit 1
gsync data/public_for_gpu.jsonl $GPU_USER@$GPU_HOST:$R/data/public.jsonl || exit 1
gsync -L $(ls -d ~/.cache/huggingface/hub/models--ai4bharat--indic-conformer-600m-multilingual/snapshots/*/assets/preprocessor.ts) $GPU_USER@$GPU_HOST:$R/data/base/ || exit 1
gssh "cd ~/$R/data && mkdir -p hfsnap && ln -sfn ../base hfsnap/assets && ls -L hfsnap/assets/preprocessor.ts"
for f in scripts/*.py scripts/*.sh; do a=$(md5sum $f | cut -d' ' -f1); b=$(gssh "md5sum ~/$R/$f" | cut -d' ' -f1); [ "$a" = "$b" ] || { log "MD5 MISMATCH $f"; exit 1; }; done
gssh "cd ~/$R && bash scripts/gpu_env_setup.sh" >> logs/gpu_env.log 2>&1; grep -q GPU_ENV_OK logs/gpu_env.log || { log "GPU env failed"; exit 1; }
# RNNT base heads: rebuilt from the public ONNX on t4 (equivalence-tested), shipped as a state dict (the GPU node has no ONNX assets for them); joint_pre_net.onnx (ReLU) is copied unchanged into the package
$PY -B -c "
import sys,torch; sys.path.insert(0,'scripts')
from model_rnnt import load_base_heads
torch.save(load_base_heads().state_dict(),'data/base_rnnt_heads.pt')" || exit 1
gsync data/base_rnnt_heads.pt $GPU_USER@$GPU_HOST:$R/data/base/ || exit 1
A=$(ls -d ~/.cache/huggingface/hub/models--ai4bharat--indic-conformer-600m-multilingual/snapshots/*/assets)
gsync -L $A/joint_pre_net.onnx $A/joint_post_net_*.onnx $GPU_USER@$GPU_HOST:$R/data/base/ || exit 1
[ "$(gssh "ls ~/$R/data/base/joint_post_net_*.onnx | wc -l" | tail -1)" = "$(ls $A/joint_post_net_*.onnx | wc -l)" ] || { log "post-net ONNX not all shipped"; exit 1; }
log "shipped and env ready"
