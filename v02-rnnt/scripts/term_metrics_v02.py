"""Clinical-term recall and false-insertion rate on HELD-OUT consults, per engine, against labels.jsonl rows (positive = spoken, found within +-20 s of t_sec;
negative / negative_confirmed = absent terms, anywhere in the transcript). Native-script words are romanised with aksharamukha (ISO, diacritics stripped), fuzzy match rapidfuzz ratio>=72.
Engines: saaras (v4 track), saaras_fill (v4 + saarasfill-20261205 gap-fill), mini (router 3.1 transcript), mini_ctc_base (BASE weights, our CTC decode, data/ft_tx/ctcbase: F2 control), ft_v2_nohint, ft_v2_hint (data/ft_tx). Compared on the consults where ALL engines have a transcript. Does not touch the eval."""
import os,sys,json,re,unicodedata,collections; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from common import *; from seglib import load_segments
from rapidfuzz import fuzz
from aksharamukha import transliterate
SC={"kn":"Kannada","hi":"Devanagari","te":"Telugu"}; THR=72
FILLST={r["consult_uid"]:r["status"] for r in tsv(os.path.expanduser("~/oc/fable/saarasfill-20261205/manifest.tsv"))}   # append-only, last row wins
held=heldout_uids(); H={r["consult_uid"]:r for r in tsv(NV2+"heldout600.tsv")}
labs=collections.defaultdict(list)
for l in open(HO_LAB+"merged_labels.jsonl"):
    r=json.loads(l)
    if r["consult_uid"] in held and r.get("complete") and not r.get("canary_hit"): labs[r["consult_uid"]].append(r)
def roman(w,lang):
    if re.search(r"[A-Za-z]",w): return re.sub(r"[^a-z]","",w.lower())
    s=transliterate.process(SC.get(lang,"Devanagari"),"ISO",w)
    return re.sub(r"[^a-z]","",unicodedata.normalize("NFKD",s.lower()).encode("ascii","ignore").decode())
def hyp_words(segs,default_lang):
    out=[]
    for s in segs:
        ws=(s.get("text") or "").split(); 
        if not ws: continue
        l=s.get("lang") or default_lang; l=(l or "").split("-")[0]; d=(s["end"]-s["start"])/len(ws)
        for i,w in enumerate(ws):
            r=roman(re.sub(r"[^\w\u0900-\u0D7F]","",w),l)
            if r: out.append((s["start"]+i*d,r))
    return out
def load(engine,uid):
    if engine in ("saaras","saaras_fill"):
        p=H[uid].get("saaras_path")
        if (not p) and engine=="saaras_fill" and FILLST.get(uid)=="ok": p=os.path.expanduser("~/oc/fable/saarasfill-20261205/tx/%s.json"%uid)
        if not p or not os.path.exists(p): return None
        t=json.load(open(p)); segs=[{"start":s["extras"]["clip_t0_s"],"end":s["extras"]["clip_t1_s"],"text":s["text"],"lang":s.get("lang")} for s in t["segments"] if s.get("extras",{}).get("clip_t0_s") is not None]
    else:
        V2_=os.path.expanduser("~/oc/fable/sttft-v2-20261205/"); p={"mini":NV1+"mini_tx/%s.json","mini_ctc_base":V2_+"data/ft_tx/ctcbase/%s.json","ft_v2_nohint":V2_+"data/ft_tx/nohint/%s.json","v02_ctc":W+"data/ft_tx_v02/ctc/%s.json","v02_rnnt":W+"data/ft_tx_v02/rnnt/%s.json"}[engine]%uid
        if not os.path.exists(p): return None
        segs=json.load(open(p))["segments"]
    return hyp_words(segs,H[uid].get("lang","en"))
def found(term,words,lo=None,hi=None):
    t=re.sub(r"\(.*?\)"," ",term); tw=[roman(x,"en") for x in re.findall(r"[A-Za-z]{3,}",t)]
    if not tw: return None
    key="".join(tw); n=len(tw)
    ws=[(tm,w) for tm,w in words if (lo is None or lo<=tm<=hi)]
    best=0
    for k in range(max(1,n-1),n+2):
        for a in range(0,max(1,len(ws)-k+1)):
            cand="".join(w for _,w in ws[a:a+k]); best=max(best,fuzz.ratio(key,cand))
    return best>=THR
engines=[e for e in os.environ.get("TM_ENGINES","saaras_fill,mini,mini_ctc_base,ft_v2_nohint,v02_ctc,v02_rnnt").split(",")]
W_={e:{} for e in engines}; common=[u for u in labs if all(load(e,u) is not None for e in engines)]
for e in engines:
    for u in common: W_[e][u]=load(e,u)
res={}; HIT={}
PK={u:H[u].get("patient_key") or u for u in common}
for e in engines:
    tp=pos=fi=neg=0; byt=collections.defaultdict(lambda:[0,0]); HIT[e]={}
    for u in common:
        c=[0,0,0,0]
        for r in labs[u]:
            if r["train_use"]=="positive":
                f=found(r["term"],W_[e][u],r["t_sec"]-20,r["t_sec"]+20)
                if f is None: continue
                pos+=1; tp+=f; c[0]+=int(f); c[1]+=1; byt[r["type"]][0]+=f; byt[r["type"]][1]+=1
            elif r["train_use"] in("negative","negative_confirmed"):
                f=found(r["term"],W_[e][u])
                if f is None: continue
                neg+=1; fi+=f; c[2]+=int(f); c[3]+=1
        HIT[e][u]=c
    res[e]={"consults":len(common),"positives":pos,"recall":round(tp/max(1,pos),4),"negatives":neg,"false_insertion_rate":round(fi/max(1,neg),4),"recall_by_type":{k:round(v[0]/max(1,v[1]),3) for k,v in byt.items()}}
# patient-cluster bootstrap (1000) for recall, false-insertion rate and paired differences
import numpy as np
pks=sorted(set(PK.values())); pi={k:i for i,k in enumerate(pks)}; us=sorted(common); cp=np.array([pi[PK[u]] for u in us])
M={e:np.array([HIT[e][u] for u in us],float) for e in engines}; rng=np.random.default_rng(20261205); BS=[]
for b_ in range(1000):
    w=np.bincount(rng.integers(0,len(pks),len(pks)),minlength=len(pks))[cp]; BS.append(w)
BS=np.array(BS)
def boot(e):
    num=BS@M[e][:,0]; den=BS@M[e][:,1]; fn=BS@M[e][:,2]; fd=BS@M[e][:,3]; return num/np.maximum(den,1),fn/np.maximum(fd,1)
BR={e:boot(e) for e in engines}
ci=lambda v:"%.3f to %.3f"%tuple(np.percentile(v,[2.5,97.5]))
for e in engines: res[e]["recall_ci95"]=ci(BR[e][0]); res[e]["fir_ci95"]=ci(BR[e][1])
PAIRS=[(a_,b_) for a_ in ("v02_rnnt","v02_ctc") for b_ in engines if b_!=a_ and not (a_=="v02_ctc" and b_=="v02_rnnt")]+[("v02_rnnt","v02_ctc")]
res["_paired"]={}
for a_,b_ in PAIRS:
    if a_ in BR and b_ in BR:
        d=BR[a_][0]-BR[b_][0]; res["_paired"]["%s - %s"%(a_,b_)]={"recall_diff":round(float(res[a_]["recall"]-res[b_]["recall"]),4),"ci95":ci(d),"fir_diff":round(float(res[a_]["false_insertion_rate"]-res[b_]["false_insertion_rate"]),4),"fir_ci95":ci(BR[a_][1]-BR[b_][1])}
os.makedirs(W+"out",exist_ok=True); json.dump(res,open(W+"out/term_metrics_v02.json","w"),indent=1,ensure_ascii=False)
L=["| engine | consults | positives | recall (95% CI, patient bootstrap) | negatives | false-insertion rate (95% CI) |","|---|---|---|---|---|---|"]
for e in engines: r=res[e]; L.append("| %s | %d | %d | %.3f (%s) | %d | %.3f (%s) |"%(e,r["consults"],r["positives"],r["recall"],r["recall_ci95"],r["negatives"],r["false_insertion_rate"],r["fir_ci95"]))
L+=["","paired differences (A - B), patient-cluster bootstrap:","","| A - B | recall diff | 95% CI | false-insertion diff | 95% CI |","|---|---|---|---|---|"]
for k_,v in res["_paired"].items(): L.append("| %s | %+.3f | %s | %+.3f | %s |"%(k_,v["recall_diff"],v["ci95"],v["fir_diff"],v["fir_ci95"]))
open(W+"out/term_metrics_v02.md","w").write("\n".join(L)+"\n"); print("\n".join(L))
