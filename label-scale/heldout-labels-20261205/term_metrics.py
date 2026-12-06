"""Clinical-term recall and false-insertion rate on HELD-OUT consults, per engine, against labels.jsonl rows (positive = spoken, found within +-20 s of t_sec;
negative / negative_confirmed = absent terms, anywhere in the transcript). Native-script words are romanised with aksharamukha (ISO, diacritics stripped), fuzzy match rapidfuzz ratio>=72.
Engines: saaras (v4 track), saaras_fill (v4 + saarasfill-20261205 gap-fill), mini (router 3.1 transcript), mini_ctc_base (BASE weights, our CTC decode, data/ft_tx/ctcbase: F2 control), ft_v2_nohint, ft_v2_hint (data/ft_tx). Compared on the consults where ALL engines have a transcript. Does not touch the eval."""
import os,sys,json,re,unicodedata,collections; sys.dont_write_bytecode=True; sys.path.insert(0,os.path.expanduser("~/oc/fable/sttft-v2-20261205/scripts"))
from common import *; from seglib import load_segments
OUTD=os.path.expanduser("~/oc/fable/heldout-labels-20261205/"); LABF=OUTD+"merged_labels.jsonl"
from rapidfuzz import fuzz
from aksharamukha import transliterate
SC={"kn":"Kannada","hi":"Devanagari","te":"Telugu"}; THR=72
FILLST={r["consult_uid"]:r["status"] for r in tsv(os.path.expanduser("~/oc/fable/saarasfill-20261205/manifest.tsv"))}   # append-only, last row wins
held=heldout_uids(); H={r["consult_uid"]:r for r in tsv(NV2+"heldout600.tsv")}
labs=collections.defaultdict(list)
for l in open(LABF):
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
        p={"mini":NV1+"mini_tx/%s.json","mini_ctc_base":W+"data/ft_tx/ctcbase/%s.json","ft_v2_nohint":W+"data/ft_tx/nohint/%s.json","ft_v2_hint":W+"data/ft_tx/hint/%s.json"}[engine]%uid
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
engines=[e for e in os.environ.get("TM_ENGINES","saaras,saaras_fill,mini,mini_ctc_base,ft_v2_nohint,ft_v2_hint").split(",")]
W_={e:{} for e in engines}; common=[u for u in labs if all(load(e,u) is not None for e in engines)]
for e in engines:
    for u in common: W_[e][u]=load(e,u)
res={}
for e in engines:
    tp=pos=fi=neg=0; byt=collections.defaultdict(lambda:[0,0])
    for u in common:
        for r in labs[u]:
            if r["train_use"]=="positive":
                f=found(r["term"],W_[e][u],r["t_sec"]-20,r["t_sec"]+20)
                if f is None: continue
                pos+=1; tp+=f; byt[r["type"]][0]+=f; byt[r["type"]][1]+=1
            elif r["train_use"] in("negative","negative_confirmed"):
                f=found(r["term"],W_[e][u])
                if f is None: continue
                neg+=1; fi+=f
    res[e]={"consults":len(common),"positives":pos,"recall":round(tp/max(1,pos),4),"negatives":neg,"false_insertion_rate":round(fi/max(1,neg),4),"recall_by_type":{k:round(v[0]/max(1,v[1]),3) for k,v in byt.items()}}
json.dump(res,open(OUTD+"term_metrics.json","w"),indent=1,ensure_ascii=False)
L=["| engine | consults | positives | recall | negatives | false-insertion rate |","|---|---|---|---|---|---|"]
for e,r in res.items(): L.append("| %s | %d | %d | %.3f | %d | %.3f |"%(e,r["consults"],r["positives"],r["recall"],r["negatives"],r["false_insertion_rate"]))
open(OUTD+"term_metrics.md","w").write("\n".join(L)+"\n"); print("\n".join(L))
