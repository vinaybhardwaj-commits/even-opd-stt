"""xlit env: forward-transliterate the top English words of the TRAIN windows to hi/kn/te so the Latin lock can learn reverse keys (train-only). Writes work/en_xlit.json {word:{lang:form}}"""
import json,re,os,sys,collections
sys.dont_write_bytecode=True
H=os.path.dirname(os.path.abspath(__file__))+"/../"; F=os.path.expanduser("~/oc/fable/")
cnt=collections.Counter()
for l in open(F+"whisperft-20261206/data/train_final.jsonl"):
    for w in re.findall(r"[A-Za-z]+",json.loads(l)["text"].lower()): cnt[w]+=1
words=[w for w,n in cnt.most_common(1800) if len(w)>=2]
import torch; torch.set_num_threads(3)
from ai4bharat.transliteration import XlitEngine
eng=XlitEngine(["hi","kn","te"],beam_width=3,rescore=False)
out={}
for i,w in enumerate(words):
    d={}
    for l in ("hi","kn","te"):
        try: r=eng.translit_word(w,lang_code=l,topk=1); d[l]=(r if isinstance(r,list) else r[l])[0]
        except Exception: pass
    out[w]=d
    if i%100==0: print(i,len(words),flush=True); json.dump({"cnt":{k:cnt[k] for k in words},"x":out},open(H+"work/en_xlit.json","w"),ensure_ascii=False)
json.dump({"cnt":{k:cnt[k] for k in words},"x":out},open(H+"work/en_xlit.json","w"),ensure_ascii=False); print("XLIT_EN_DONE")
