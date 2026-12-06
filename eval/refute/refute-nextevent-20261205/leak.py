import json,re,collections,sys
H="/home/eta/oc/fable/nextevent-20261205/"
out=[json.loads(l) for l in open(H+"outcomes.jsonl")]
hist={json.loads(l)["consult_uid"]:json.loads(l) for l in open(H+"history.jsonl")}
# 1 history dates
bad=0; same=0; tot=0
def dates(x):
    s=json.dumps(x); return re.findall(r'"(\d{4}-\d{2}-\d{2})',s)
for u,h in hist.items():
    cd=h["consult_at"][:10]
    hh=dict(h); hh.pop("consult_at")
    for d in dates(hh):
        tot+=1
        if d>cd: bad+=1
        if d==cd: same+=1
print("history dates",tot,"after consult",bad,"same day",same)
# 2 T1 days
C=collections.Counter(); D0=collections.Counter(); neg=0
for o in out:
    T=o["T1"]
    for typ in ("drug","test","procedure"):
        for k,v in T[typ].items():
            C[typ]+=1
            if v["days"]<0: neg+=1
            if v["days"]==0: D0[(typ,v["src"])]+=1
    for typ in ("admission","next_visit"):
        if T[typ]:
            C[typ]+=1
            if T[typ]["days"]<=0: D0[(typ,T[typ]["src"])]+=1
print("T1 items",dict(C),"neg days",neg); print("day0",dict(D0))
# drug overlap T0 vs T1
pos=0; inT0=0; inT0_d0=0; cons_any=0; cons_onlyT0=0
for o in out:
    t0=set(o["T0"]["drug"]); t1=o["T1"]["drug"]
    if t1: cons_any+=1
    if t1 and set(t1)<=t0: cons_onlyT0+=1
    for k,v in t1.items():
        pos+=1
        if k in t0:
            inT0+=1
            if v["days"]<=1: inT0_d0+=1
print("T1 drug pairs",pos,"also in T0",inT0,"of which days<=1",inT0_d0,"; consults w/ T1 drug",cons_any,"whose T1 drugs all in T0",cons_onlyT0)
src=collections.Counter(v["src"] for o in out for v in o["T1"]["drug"].values()); print("drug src",dict(src))
dd=collections.Counter(min(v["days"],8) for o in out for v in o["T1"]["drug"].values()); print("drug days hist(8=8+)",sorted(dd.items()))
# T0 overlap for tests/procs
for typ in ("test","procedure"):
    p=i=0
    for o in out:
        if not o["T1"]["kx_linked"]: continue
        for k,v in o["T1"][typ].items():
            if k in ("other test","other surgery"): continue
            p+=1; i+= k in o["T0"][typ]
    print(typ,"T1 pos",p,"in T0",i)
# consult-level positives on kx set
kx=[o for o in out if o["T1"]["kx_linked"]]
print("kx",len(kx))
for typ in ("test","procedure"):
    print(typ,"consults with pos",sum(1 for o in kx if set(o["T1"][typ])-{"other test","other surgery"}),"patients",len({o["patient_key"] for o in kx if set(o["T1"][typ])-{"other test","other surgery"}}))
print("admission consults",sum(1 for o in kx if o["T1"]["admission"]), "admission days",sorted(o["T1"]["admission"]["days"] for o in kx if o["T1"]["admission"]), [o["T1"]["admission"]["src"] for o in kx if o["T1"]["admission"]])
print("adm outside kx",sum(1 for o in out if o["T1"]["admission"] and not o["T1"]["kx_linked"]))
print("next_visit pos",sum(1 for o in out if o["T1"]["next_visit"]), "days",collections.Counter(min(o["T1"]["next_visit"]["days"],8) for o in out if o["T1"]["next_visit"]))
print("drug consults pos",sum(1 for o in out if o["T1"]["drug"]))
# surgery-flag vs procedure/adm
sf=[o for o in kx if o["T0"]["surgery_flag"]]
print("kx surgery_flag",len(sf),"with T1 proc",sum(1 for o in sf if o["T1"]["procedure"]),"with adm",sum(1 for o in sf if o["T1"]["admission"]))
nsf=[o for o in kx if not o["T0"]["surgery_flag"]]
print("kx no-flag",len(nsf),"with T1 proc",sum(1 for o in nsf if o["T1"]["procedure"]),"with adm",sum(1 for o in nsf if o["T1"]["admission"]))
