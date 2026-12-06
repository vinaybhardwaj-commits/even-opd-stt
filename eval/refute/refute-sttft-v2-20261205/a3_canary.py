import json,os,re,sys,collections
sys.path.insert(0,os.path.expanduser("~/oc/fable/sttft-v2-20261205/scripts"))
from common import *
from rapidfuzz import fuzz
D=[json.loads(l) for l in open(W+"data/window_decisions.jsonl")]
H=json.load(open(W+"data/windows_hints.json"))
idx={json.loads(l)["consult_uid"]:json.loads(l) for l in open(W+"data/index.jsonl")}
cache={}
for l in open(W+"data/xlit_cache.jsonl"): r=json.loads(l); cache[(r["w"],r["lang"])]=r["out"]
LX=json.load(open(W+"data/lexicon_v1.json"))["global"]
CLW=set(w for w,c in LX["generic"])|set(w for w,c in LX["inv"])|set(w for w,c in sorted(LX["brand"],key=lambda x:-x[1])[:700])|set(w for w,c in LX["dx"] if len(w)>=6)
ALLBR=set(w for w,c in LX["brand"])|set(w for w,c in LX["generic"])
for k in ("hi","w000"): pass
for d in D[:0]: pass
print("example hints",{k:H[k] for k in ["gnrhls6ajsutbcj5e9m1op39fk","2s6md0jv6qog0ugm24p0n8583c","td8jjmv4lf0lhkkt1ot1ro77g8"] if k in H})
# patient other-consult terms (all labels, any consult of same patient other than this)
LAB=os.path.expanduser("~/oc/fable/labelrun-v2-20261205/labels.jsonl")
byp=collections.defaultdict(lambda:collections.defaultdict(set)); allterms=collections.defaultdict(set)
for l in open(LAB):
    r=json.loads(l)
    if r["role"]=="decoy": continue
    ws={w.lower() for t in [r["term"]]+list(r.get("aliases") or []) for w in re.findall(r"[A-Za-z]+",t or "") if len(w)>=4}
    byp[r["patient_key"]][r["consult_uid"]]|=ws; allterms[r["consult_uid"]]|=ws
LAT=re.compile(r"[A-Za-z]+")
passed=[d for d in D if d["decision"] in ("replace","splice") and d["neon"]]
n_multi=0; other_hits=[]; hint_new=[]; canary_soft=[]
STOP={"tablet","tablets","medicine","medicines","test","tests","blood","sugar","pain","daily","morning","night","once","twice","plus","forte","syrup","cream","drops"}
for d in passed:
    uid=d["uid"]; pk=idx[uid]["patient_key"]; own={w for t in H[uid]["terms"] for w in re.findall(r"[a-z]+",t.lower()) if len(w)>=4}|allterms[uid]
    others=set().union(*[v for c,v in byp[pk].items() if c!=uid]) if len(byp[pk])>1 else set()
    if len(byp[pk])>1: n_multi+=1
    nl={x.lower() for x in LAT.findall(d["neon"]) if len(x)>=4}
    sal={x.lower() for x in LAT.findall(d["saaras"])}
    # native forms in saaras too
    def in_saaras(x): return x in sal or (cache.get((x,d["lang"])) and any(fuzz.ratio(cache[(x,d["lang"])],y)>=80 for y in d["saaras"].split()))
    for x in nl:
        if x in STOP: continue
        if x in others and x not in own and not in_saaras(x): other_hits.append((d["wid"],x))
        if x in own and not in_saaras(x) and (x in ALLBR or x in CLW): hint_new.append((d["wid"],d["decision"],x))
    # soft canary: canary words written in native script or fuzz 80-89
    for c in H[uid]["canaries"]:
        for cw in re.findall(r"[A-Za-z]+",c):
            if len(cw)<5: continue
            nat=cache.get((cw.lower(),d["lang"]))
            lat=any(80<=fuzz.ratio(x,cw.lower())<90 for x in nl)
            natm=nat and any(fuzz.ratio(nat,y)>=85 for y in d["neon"].split())
            if (lat or natm) and not in_saaras(cw.lower()): canary_soft.append((d["wid"],c,d["decision"]))
print("passed windows",len(passed),"of which patient has >1 labelled consult:",n_multi)
print("other-consult terms of same patient, absent from this consult terms & Saaras, written by Neon:",len(other_hits),other_hits[:20])
print("own-hint clinical words Neon wrote that Saaras window lacks:",len(hint_new),"in windows",len({w for w,_,_ in hint_new}))
print(collections.Counter(x for _,_,x in hint_new).most_common(30))
print("soft canary (fuzz80-89 latin or native-script) in PASSED windows:",len(canary_soft),canary_soft[:15])
# exposure: canary terms per window and own terms per window
nc=sum(len(H[d["uid"]]["canaries"]) for d in D if d["neon"]); no=sum(len(H[d["uid"]]["terms"]) for d in D if d["neon"])
print("canary exposures",nc,"own-term exposures",no,"canary hit rate per exposure %.4f"%(28/nc),"=> expected false own-term insertions if equally tempting: %.0f"%(28/nc*no))
json.dump({"other_hits":other_hits,"hint_new":hint_new,"canary_soft":canary_soft},open(os.path.expanduser("~/oc/fable/refute-sttft-v2-20261205/a3_out.json"),"w"),ensure_ascii=False)
