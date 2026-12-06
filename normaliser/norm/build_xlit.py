"""Run inside the xlit env (sttft-v3 venv_xlit). Forward-transliterate each lexicon token to hi/kn/te (top-2). Writes work/lex_xlit.json {token:{lang:[forms]}}"""
import json,re,os,sys
sys.dont_write_bytecode=True
H=os.path.dirname(os.path.abspath(__file__))+"/../"
lex=json.load(open(H+"work/lex_base.json"))
toks=sorted({t.lower() for e in lex["entries"] if e["kind"] in("generic","brand") or (e["kind"]=="test" and len(e["canon"].split())<=2) for t in re.findall(r"[A-Za-z]{5,}",e["canon"])})
import torch; torch.set_num_threads(4)
from ai4bharat.transliteration import XlitEngine
eng=XlitEngine(["hi","kn","te"],beam_width=3,rescore=False)
out={}
for i,t in enumerate(toks):
    d={}
    for l in ("hi","kn","te"):
        try: r=eng.translit_word(t,lang_code=l,topk=1); d[l]=r if isinstance(r,list) else r[l]
        except Exception as ex: d[l]=[]
    out[t]=d
    if i%50==0: print(i,len(toks),flush=True); json.dump(out,open(H+"work/lex_xlit.json","w"),ensure_ascii=False)
json.dump(out,open(H+"work/lex_xlit.json","w"),ensure_ascii=False); print("XLIT_DONE",len(out))
