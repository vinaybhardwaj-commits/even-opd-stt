"""v0.3 pool step 2: admitted universe for the clean pool consults (class=clean, Saaras v4 text with >=1 word). Same schema as sttft-v3 data/universe.json (cat 'P').
Split rule identical to v3_universe.py: labelrun-v2 split / v0.2 universe patient split, else sha256(pk|v02split)%100<10 -> dev else train.  Asserts: no held-out uid/patient, no test patient."""
import sys,os,json,csv,hashlib,collections
sys.dont_write_bytecode=True
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); from common import *
P=os.path.expanduser("~/oc/fable/saarasv4-pool-20261205/")
K=json.load(open(W+"data/pool_keys.json")); man={}
for r in tsv(P+"manifest.tsv"): man[r["consult_uid"]]=r
held_p=heldout_patients(); held_u=heldout_uids()
split0={r["consult_uid"]:r for r in tsv(LAB0+"split.tsv")}; test_p={r["patient_key"] for r in split0.values() if r["split"]=="test"}
pk_split={}
for r in split0.values(): pk_split.setdefault(r["patient_key"],r["split"])
U2=json.load(open(os.path.expanduser("~/oc/fable/sttft-v3-20261205/data/universe.json")))
for u,c in U2.items():
    for p in c["all_patients"]: pk_split.setdefault(p,c["split"])
dev_h=lambda pk: int(hashlib.sha256((pk+"|v02split").encode()).hexdigest(),16)%100
out={}; rep=collections.Counter()
for u,k in sorted(K.items()):
    if k["class"]!="clean": continue
    m=man[u]
    if m["status"]!="ok": rep["clean_but_empty_text"]+=1; continue
    fp=P+"tx/%s.json"%u
    try: t=json.load(open(fp)); nw=sum(len((s.get("text") or "").split()) for s in t.get("segments") or [])
    except Exception: rep["tx_unreadable"]+=1; continue
    if nw<1: rep["clean_but_no_words"]+=1; continue
    ps=k["keys"]; pk=sorted(ps)[0]
    sp=next((pk_split[p] for p in sorted(ps) if p in pk_split),None) or ("dev" if dev_h(pk)<10 else "train")
    if sp not in ("train","dev"): rep["X_split_"+sp]+=1; continue
    out[u]={"consult_uid":u,"cat":"P","saaras":fp,"saaras_mode":m["mode"] or "transcribe","fill":False,"patient_key":pk,"all_patients":sorted(ps),"split":sp,"labelled":False,"rx_linked":bool(k["rx_direct"] or k["rx_via_step"]),
           "mapped_consult":k["mapped_consult"],"pqm":k["pqm"],"routes":k["routes"],"words":nw}
    rep["admitted"]+=1; rep["admitted_"+sp]+=1
assert not any(set(c["all_patients"])&held_p for c in out.values()),"HELD-OUT PATIENT IN POOL UNIVERSE"
assert not any(u in held_u or (c["mapped_consult"] in held_u) for u,c in out.items()),"HELD-OUT CONSULT IN POOL UNIVERSE"
assert not any(set(c["all_patients"])&test_p for c in out.values()),"TEST PATIENT IN POOL UNIVERSE"
assert not (set(out)&set(U2)),"overlap with v0.2 universe"
json.dump(out,open(W+"data/universe.json","w"))
with open(W+"data/pm_all.json","w") as f: json.dump({u:c["all_patients"] for u,c in out.items()},f)
json.dump(dict(rep),open(W+"data/universe_report.json","w"),indent=1); print(dict(rep))
