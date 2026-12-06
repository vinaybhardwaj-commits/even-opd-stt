. $HOME/oc/fable/sttft-v3-20261205/stages/env.sh
ensure_vm; . state/gpu.env; R=oc/fable/sttft-v3-20261205
# held-out consult segments (same manifest as v0.1) through the v0.2 CTC and RNNT paths; smoke on 5 consults first
gssh "cd ~/$R && . venv/bin/activate && rm -rf data/ft_tx_v02smoke && bash scripts/hb_run.sh logs/hb_decode.log python -B scripts/decode_v02.py --enc work/winner.pt --heads work/rnnt_best.pt --mode both --out data/ft_tx_v02smoke --audio data/decode_audio --segs data/decode_segs.jsonl --limit 5" >> logs/decode_v02.log 2>&1
gssh "cd ~/$R && python3 - <<'PY'
import json,glob
R={'kn':(0x0C80,0x0CFF),'hi':(0x0900,0x097F),'te':(0x0C00,0x0C7F)}
n=bad=0
for md in ('ctc','rnnt'):
    fs=glob.glob('data/ft_tx_v02smoke/%s/*.json'%md); assert len(fs)==5,(md,len(fs))
    for f in fs:
        for s in json.load(open(f))['segments']:
            if not str(s.get('engine','')).startswith('indicconformer-ft-v02'): continue
            n+=1; t=s['text']; lo,hi=R.get(s['lang'],(0,0x10FFFF)); own=sum(1 for c in t if lo<=ord(c)<=hi); L=sum(1 for c in t if c.isalpha())
            if not t.strip() or own<0.5*max(L,1): bad+=1
print('SMOKE_OK' if n>0 and bad==0 else 'SMOKE_BAD %d of %d'%(bad,n))
PY" >> logs/decode_v02.log 2>&1
grep -q SMOKE_OK logs/decode_v02.log || { log "decode smoke failed"; exit 1; }
gssh "cd ~/$R && . venv/bin/activate && bash scripts/hb_run.sh logs/hb_decode.log python -B scripts/decode_v02.py --enc work/winner.pt --heads work/rnnt_best.pt --mode both --out data/ft_tx_v02 --audio data/decode_audio --segs data/decode_segs.jsonl" >> logs/decode_v02.log 2>&1
grep -q DECODE_DONE logs/decode_v02.log || { log "decode failed"; exit 1; }
mkdir -p data/ft_tx_v02; gsync $GPU_USER@$GPU_HOST:$R/data/ft_tx_v02/ data/ft_tx_v02/ || exit 1
