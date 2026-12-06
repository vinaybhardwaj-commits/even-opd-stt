"""CPU re-decode (nohint greedy CTC) of IndicConformer segments that the router sent to the WRONG Indic language slice, forcing the consult language:
logits restricted to that language's vocab slice (Masks.lang_logprobs) = the decode-time script lock. Read-only on other trees. PHI stays on t4.
usage: forced_decode.py [--check N] [--out work/forced_nohint.json]   --check N: reproduce N correctly-routed segments first (sanity)"""
import os,sys,json,csv,argparse,time
sys.dont_write_bytecode=True
F=os.path.expanduser("~/oc/fable/"); sys.path.insert(0,F+"sttft-v3-20261205/scripts")
import torch,soundfile as sf
torch.set_num_threads(int(os.environ.get("NT","8")))
from model_ctc import IndicCTC,Feat,Masks
from tok import Tok
ap=argparse.ArgumentParser(); ap.add_argument("--check",type=int,default=0); ap.add_argument("--limit",type=int,default=0); ap.add_argument("--orig",action="store_true",help="control: decode with the ORIGINAL routed language (CPU fp32), to separate the effect of forcing from GPU-bf16 vs CPU-fp32 noise"); ap.add_argument("--out",default=os.path.dirname(os.path.abspath(__file__))+"/work/forced_nohint.json"); a=ap.parse_args()
H={r["consult_uid"]:r["lang"].split("-")[0] for r in csv.DictReader(open(F+"nextevent-v2-20261205/heldout600.tsv"),delimiter="\t")}
m=IndicCTC(); sd=torch.load(F+"sttft-v2-20261205/out/best.pt",map_location="cpu"); m.load_state_dict(sd.get("model",sd)); m.eval(); Fe=Feat("cpu"); K=Masks("cpu"); toks={l:Tok(l,K.vocab) for l in ("kn","hi","te")}
AUD=F+"sttft-v2-20261205/data/decode_audio/"
def dec(uid,i,lang):
    x=sf.read("%s%s/%d.flac"%(AUD,uid,i),dtype="float32")[0]
    with torch.no_grad():
        ft,fl=Fe([x]); lg,ol=m(ft,fl); lp=K.lang_logprobs(lg.float(),[lang])[0,:int(ol[0])]
    u=torch.unique_consecutive(lp.argmax(-1)).tolist(); return toks[lang].decode([q for q in u if q!=256])
if __name__=="__main__":
    rows=[json.loads(l) for l in open(F+"sttft-v2-20261205/data/decode_segs.jsonl")]
    if a.check:
        n=ok=0
        for r in rows:
            orig=json.load(open(F+"sttft-v2-20261205/data/ft_tx/nohint/%s.json"%r["uid"]))["segments"]
            for i in r["ic_idx"]:
                if r["segments"][i]["lang"] in toks and os.path.exists("%s%s/%d.flac"%(AUD,r["uid"],i)):
                    t=time.time(); g=dec(r["uid"],i,r["segments"][i]["lang"]); n+=1; ok+=(g.split()==orig[i]["text"].split()); print("check",n,ok,round(time.time()-t,1),"s",flush=True)
                    if n>=a.check: break
            if n>=a.check: break
        print("REPRO",ok,"of",n); sys.exit()
    out={}; todo=[]
    for r in rows:
        cl=H.get(r["uid"])
        if cl in toks:
            for i in r["ic_idx"]:
                if r["segments"][i]["lang"]!=cl and r["segments"][i]["lang"] in toks and os.path.exists("%s%s/%d.flac"%(AUD,r["uid"],i)): todo.append((r["uid"],i,cl))
    if a.limit: todo=todo[:a.limit]
    rows_lang={(r["uid"],i):r["segments"][i]["lang"] for r in rows for i in r["ic_idx"]}
    t0=time.time()
    for k,(u,i,cl) in enumerate(todo):
        out.setdefault(u,{})[str(i)]=dec(u,i,(rows_lang[(u,i)] if a.orig else cl))
        if k%20==0: print(k,len(todo),round(time.time()-t0),"s",flush=True); json.dump(out,open(a.out,"w"),ensure_ascii=False)
    json.dump(out,open(a.out,"w"),ensure_ascii=False); print("FORCED_DONE",len(todo))
