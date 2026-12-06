import json,os,collections,re
from nx import *
LO=json.load(open(LAB+"linked_old.json"))["items"]
idx={}
for l in open(os.path.expanduser("~/eta-data/consult/clips/index.jsonl")):
    try:d=json.loads(l)
    except Exception: continue
    idx[d["consult_uid"]]=d
raw=json.load(open(H+"raw_t0.json"))
R={r["consult_uid"]:r for r in raw["rx"]}
ind={i["uid"]:i for i in raw["ind"]}
meds=collections.Counter(m["rx"] for m in raw["meds"]); inv=collections.Counter(m["rx"] for m in raw["inv"] if not m["nr"]); ref=collections.Counter(m["rx"] for m in raw["ref"])
did={d["presc_uid"]:d["did"] for d in raw["dp"]}
rs=collections.defaultdict(bool)
for p in raw["poms"]: rs[p["did"]]|=bool(p["rs"])
# saaras files
sf=collections.defaultdict(list)
for f in open(H+"saaras_files.txt").read().split():
    m=re.search(r"/_consults/([^/]+)/tracks/",f)
    if m: sf[m.group(1)].append(f)
pool=[]
miss=collections.Counter()
for u,v in LO.items():
    if v["ist_date"]>"2026-11-04" or v["minutes"]<2: continue
    r=R.get(u)
    if not r: miss["norx"]+=1; continue
    if not r["patient"] or r["patient"] not in ind: miss["nopat"]+=1; continue
    uhid=(ind[r["patient"]]["kx_uhid"] or "").strip()
    if not uhid: miss["nouhid"]+=1; continue
    t0n=meds[r["uid"]]+inv[r["uid"]]+ref[r["uid"]]+int(rs.get(did.get(r["uid"]),False))+int(bool(r["adm"]))+v["n_signed"]
    if not t0n: miss["noT0"]+=1; continue
    fs=sf.get(u)
    if not fs: miss["nosaaras"]+=1; continue
    fs=sorted(fs,key=lambda f:os.path.getmtime(f))
    best=None
    for f in reversed(fs):
        try: d=json.load(open(f))
        except Exception: continue
        if d.get("status")!="ok": continue
        segs=d.get("segments") or []
        words=sum(len((s.get("text") or "").split()) for s in segs)
        if words<100: continue
        lc=collections.Counter()
        for s in segs: lc[s.get("lang") or "?"]+=len((s.get("text") or "").split())
        best=(f,words,lc.most_common(1)[0][0],len(fs)); break
    if not best: miss["saaras_bad"]+=1; continue
    c=idx[u]
    pool.append(dict(consult_uid=u,patient_uid=r["patient"],patient_key=pkey(r["patient"]),uhid=uhid,consult_at=c["t_open"].replace(" ","T")[:19]+"+05:30",ist_date=v["ist_date"],doctor_id=r["doctor_uid"],doctor=r["dn"],room=c.get("room_slug"),minutes=v["minutes"],rx_uid=r["uid"],rx_ts=r["ts"],saaras=best[0],words=best[1],lang=best[2],n_saaras_files=best[3],t0n=t0n))
print("pool",len(pool),dict(miss))
print("patients",len({p["patient_key"] for p in pool}))
print(collections.Counter(p["doctor"] for p in pool).most_common(15))
print(collections.Counter(p["lang"] for p in pool).most_common(10))
print(collections.Counter(p["n_saaras_files"] for p in pool))
json.dump(pool,open(H+"pool.json","w"))
