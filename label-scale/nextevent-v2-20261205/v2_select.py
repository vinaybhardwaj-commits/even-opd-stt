import json,os,sys,random,math,collections,re,datetime as dt
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from nx import *
V=os.path.expanduser("~/oc/fable/nextevent-v2-20261205/"); V1=os.path.expanduser("~/oc/fable/nextevent-20261205/")
IST=dt.timezone(dt.timedelta(hours=5,minutes=30))
LO=json.load(open(LAB+"linked_old.json"))["items"]
idx={}
for l in open(os.path.expanduser("~/eta-data/consult/clips/index.jsonl")):
    try:d=json.loads(l)
    except Exception: continue
    idx[d["consult_uid"]]=d
raw=json.load(open(V1+"raw_t0.json")); R={r["consult_uid"]:r for r in raw["rx"]}; ind={i["uid"]:i for i in raw["ind"]}
meds=collections.Counter(m["rx"] for m in raw["meds"]); inv=collections.Counter(m["rx"] for m in raw["inv"] if not m["nr"]); ref=collections.Counter(m["rx"] for m in raw["ref"])
did={d["presc_uid"]:d["did"] for d in raw["dp"]}; rs=collections.defaultdict(bool)
for p in raw["poms"]: rs[p["did"]]|=bool(p["rs"])
# saaras: latest successful v4 track per consult (any mode)
sf=collections.defaultdict(list)
for f in open(V1+"saaras_files.txt").read().split():
    m=re.search(r"/_consults/([^/]+)/tracks/",f)
    if m: sf[m.group(1)].append(f)
def saaras_of(u):
    best=None
    for f in sorted(sf.get(u,[]),key=os.path.getmtime,reverse=True):
        try: d=json.load(open(f))
        except Exception: continue
        segs=d.get("segments") or []
        words=sum(len((s.get("text") or "").split()) for s in segs)
        if d.get("status")!="ok" or words==0: continue
        lc=collections.Counter()
        for s in segs: lc[s.get("lang") or "?"]+=len((s.get("text") or "").split())
        mode=(d.get("config",{}).get("job_parameters") or {}).get("mode") or "?"
        return dict(path=f,mode=mode,words=words,lang=lc.most_common(1)[0][0])
    return dict(path="",mode="none",words=0,lang="none")
pool=[]; miss=collections.Counter()
for u,v in LO.items():
    if v["ist_date"]>"2026-11-04" or v["minutes"]<2: continue
    r=R.get(u)
    if not r: miss["norx"]+=1; continue
    if not r["patient"] or r["patient"] not in ind: miss["nopat"]+=1; continue
    t0n=meds[r["uid"]]+inv[r["uid"]]+ref[r["uid"]]+int(rs.get(did.get(r["uid"]),False))+int(bool(r["adm"]))+v["n_signed"]
    if not t0n: miss["noT0"]+=1; continue
    s=saaras_of(u); c=idx[u]
    pool.append(dict(consult_uid=u,patient_uid=r["patient"],patient_key=pkey(r["patient"]),uhid=(ind[r["patient"]]["kx_uhid"] or "").strip(),consult_at=c["t_open"].replace(" ","T")[:19]+"+05:30",ist_date=v["ist_date"],doctor_id=r["doctor_uid"],doctor=r["dn"],room=c.get("room_slug"),minutes=v["minutes"],rx_uid=r["uid"],rx_ts=r["ts"],saaras=s["path"],saaras_mode=s["mode"],words=s["words"],lang=s["lang"],t0n=t0n))
print("pool",len(pool),dict(miss),"patients",len({p["patient_key"] for p in pool}))
# KX linkage strictly from dated history before consult_at
uhs=sorted({p["uhid"] for p in pool if p["uhid"]})
first={}
for tb,col in (("kx_billing_records","order_date_time"),("kx_ip_admissions","admission_date_time"),("kx_appointment_records","appointment_date_time"),("kx_op_pharmacy_billings","transaction_date_time")):
    for r in qin("select uhid,min(%s)::text m from %s where uhid in (%%s) group by 1"%(col,tb),uhs,200):
        if r["m"] and (r["uhid"] not in first or r["m"]<first[r["uhid"]]): first[r["uhid"]]=r["m"]
def P(s): return dt.datetime.fromisoformat(s.replace(" ","T"))
for p in pool:
    f=first.get(p["uhid"]); p["kx_pre"]=bool(f and P(f).astimezone(IST)<P(p["consult_at"]))
print("kx_pre",sum(p["kx_pre"] for p in pool))
json.dump(pool,open(V+"pool_v2.json","w"))
v1sel=json.load(open(V1+"heldout_full.json")); have={c["patient_key"] for c in v1sel}
pm={p["consult_uid"]:p for p in pool}
base=[pm[c["consult_uid"]] for c in v1sel]
N=600; rng=random.Random(20261205)
bypat=collections.defaultdict(list)
for p in pool:
    if p["patient_key"] not in have: bypat[p["patient_key"]].append(p)
dc=collections.Counter(p["doctor_id"] for p in pool); big=[d for d,n in dc.items() if n>=20]
w={d:math.sqrt(dc[d]) for d in big}; rest=math.sqrt(sum(n for d,n in dc.items() if d not in w)); s=sum(w.values())+rest
dq={d:N*w[d]/s for d in big}; dq["_other"]=N*rest/s
lc=collections.Counter(p["lang"] for p in pool); lw={l:math.sqrt(n) for l,n in lc.items()}; ls=sum(lw.values()); lq={l:N*lw[l]/ls for l in lw}
kc=collections.Counter(p["kx_pre"] for p in pool); kw={k:math.sqrt(n) for k,n in kc.items()}; ks=sum(kw.values()); kq={k:N*kw[k]/ks for k in kw}
dk=lambda d:d if d in dq else "_other"
dgot=collections.Counter(dk(c["doctor_id"]) for c in base); lgot=collections.Counter(c["lang"] for c in base); kgot=collections.Counter(c["kx_pre"] for c in base)
pats=sorted(bypat); rng.shuffle(pats); chosen=[]; total=len(base)
while total<N:
    best=None
    for pk in pats:
        if pk in chosen: continue
        cs=bypat[pk]
        if total+len(cs)>N: continue
        sc=0
        for c in cs:
            sc+=(dq[dk(c["doctor_id"])]-dgot[dk(c["doctor_id"])])/dq[dk(c["doctor_id"])]+0.5*(lq[c["lang"]]-lgot[c["lang"]])/lq[c["lang"]]+0.5*(kq[c["kx_pre"]]-kgot[c["kx_pre"]])/kq[c["kx_pre"]]
        sc=sc/len(cs)-0.15*(len(cs)-1)
        if best is None or sc>best[0]+1e-9: best=(sc,pk)
    if best is None: break
    pk=best[1]; chosen.append(pk); total+=len(bypat[pk])
    for c in bypat[pk]: dgot[dk(c["doctor_id"])]+=1; lgot[c["lang"]]+=1; kgot[c["kx_pre"]]+=1
add=[c for pk in chosen for c in bypat[pk]]; add.sort(key=lambda c:(c["consult_at"],c["consult_uid"]))
print("added",len(add),"patients",len(chosen))
print(collections.Counter(c["doctor"] for c in add).most_common(12)); print(collections.Counter(c["lang"] for c in add)); print(collections.Counter(c["saaras_mode"] for c in add),collections.Counter(c["kx_pre"] for c in add))
cols=["consult_uid","patient_key","consult_at","doctor_id","doctor","lang","room","minutes","words","saaras_mode","kx_pre","saaras_path","audio_path","rx_uid"]
def rows(L,fn):
    with open(V+fn,"w") as f:
        f.write("\t".join(cols)+"\n")
        for c in L:
            r=dict(c); r["saaras_path"]=c["saaras"]; r["audio_path"]="~/eta-data/consult/clips/"+LO[c["consult_uid"]]["path"]+"/consult.flac (local if present else R2 ea:eta-audio/"+LO[c["consult_uid"]]["r2_prefix"]+"/consult.flac)"
            f.write("\t".join(str(r[k]).replace("\t"," ") for k in cols)+"\n")
rows(add,"heldout_add.tsv")
allsel=sorted(base+add,key=lambda c:(c["consult_at"],c["consult_uid"]))
rows(allsel,"heldout600.tsv")
open(V+"heldout_patients600.txt","w").write("\n".join(sorted({c["patient_key"] for c in allsel}))+"\n")
json.dump(allsel,open(V+"heldout_full.json","w")); os.chmod(V+"heldout_full.json",0o600)
print("total",len(allsel),"patients",len({c["patient_key"] for c in allsel}))
