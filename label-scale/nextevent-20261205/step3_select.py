import json,random,collections,math,datetime
from nx import *
pool=json.load(open(H+"pool.json"))
rng=random.Random(20261205)
N=300
bypat=collections.defaultdict(list)
for p in pool: bypat[p["patient_key"]].append(p)
dc=collections.Counter(p["doctor_id"] for p in pool)
big=[d for d,n in dc.items() if n>=20]
w={d:math.sqrt(dc[d]) for d in big}; s=sum(w.values())
rest_w=math.sqrt(sum(n for d,n in dc.items() if d not in w))
s+=rest_w
dq={d:N*w[d]/s for d in big}; dq["_other"]=N*rest_w/s
lc=collections.Counter(p["lang"] for p in pool)
lw={l:math.sqrt(n) for l,n in lc.items()}; ls=sum(lw.values())
lq={l:N*lw[l]/ls for l in lw}
dgot=collections.Counter(); lgot=collections.Counter()
dk=lambda d: d if d in dq else "_other"
pats=sorted(bypat); rng.shuffle(pats)
chosen=[]; total=0
while total<N:
    best=None
    for pk in pats:
        if pk in chosen: continue
        cs=bypat[pk]
        if total+len(cs)>N: continue
        sc=0
        for c in cs:
            sc+=(dq[dk(c["doctor_id"])]-dgot[dk(c["doctor_id"])])/dq[dk(c["doctor_id"])]
            sc+=0.5*(lq[c["lang"]]-lgot[c["lang"]])/lq[c["lang"]]
        sc/=len(cs)
        sc-=0.15*(len(cs)-1)   # slight preference for single-consult patients
        if best is None or sc>best[0]+1e-9: best=(sc,pk)
    if best is None: break
    pk=best[1]; chosen.append(pk); total+=len(bypat[pk])
    for c in bypat[pk]: dgot[dk(c["doctor_id"])]+=1; lgot[c["lang"]]+=1
sel=[c for pk in chosen for c in bypat[pk]]
sel.sort(key=lambda c:(c["consult_at"],c["consult_uid"]))
print("selected",len(sel),"patients",len(chosen))
print(collections.Counter(c["doctor"] for c in sel).most_common(20))
print(collections.Counter(c["lang"] for c in sel))
print(min(c["consult_at"] for c in sel),max(c["consult_at"] for c in sel))
cols=["consult_uid","patient_key","consult_at","doctor_id","doctor","lang","room","minutes","words","saaras_path","audio_path","rx_uid"]
LO=json.load(open(LAB+"linked_old.json"))["items"]
with open(H+"heldout.tsv","w") as f:
    f.write("\t".join(cols)+"\n")
    for c in sel:
        row=dict(c); row["saaras_path"]=c["saaras"]; row["audio_path"]="~/eta-data/consult/clips/"+LO[c["consult_uid"]]["path"]+"/consult.flac (local if present else R2 ea:eta-audio/"+LO[c["consult_uid"]]["r2_prefix"]+"/consult.flac)"
        f.write("\t".join(str(row[k]).replace("\t"," ") for k in cols)+"\n")
open(H+"heldout_patients.txt","w").write("\n".join(sorted({c["patient_key"] for c in sel}))+"\n")
json.dump(sel,open(H+"heldout_full.json","w"))   # PHI-bearing (patient uid, uhid) stays on t4, 0600
os.chmod(H+"heldout_full.json",0o600)
