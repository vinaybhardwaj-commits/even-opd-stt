import sys,os,csv,json,hashlib,collections,datetime as dt
sys.path.insert(0,os.path.expanduser("~/dev/eta-lab/studies/2026-09-24-surgery-30"))
import mb
H=lambda s: hashlib.sha256(str(s).encode()).hexdigest()[:12]
P=os.path.expanduser("~/oc/fable/saarasv4-pool-20261205/")
cl=list(csv.DictReader(open(P+"targets_clean.tsv"),delimiter="\t")); un=list(csv.DictReader(open(P+"targets_unknown.tsv"),delimiter="\t"))
T=json.load(open("data/probe_tx.json"))
docs=sorted({t["doctor_uid"] for t in T.values() if t.get("doctor_uid")})
ts=[t["start_at"] for t in T.values() if t.get("start_at")]
lo,hi=min(ts)[:10],max(ts)[:10]; print(len(docs),lo,hi)
IN=",".join("\x27%s\x27"%d for d in docs)
r=[]
d0=dt.date.fromisoformat(lo)-dt.timedelta(days=1); d1=dt.date.fromisoformat(hi)+dt.timedelta(days=2)
d=d0
while d<d1:
    c,rr,tr=mb.query("select doctor_uid,_parent_id,consult_uid,_create_time from \"individuals-prescriptions\" where doctor_uid in (%s) and _create_time>=\x27%s+05:30\x27 and _create_time<\x27%s+05:30\x27"%(IN,d.isoformat(),(d+dt.timedelta(days=1)).isoformat()))
    assert not tr,("trunc",d); r+=rr; d+=dt.timedelta(days=1)
print(len(r),tr)
import re
def p(s):
    s=s.replace("Z","+00:00"); s=re.sub(r"\.(\d+)",lambda m:"."+(m.group(1)+"000000")[:6],s); return dt.datetime.fromisoformat(s)
RX=collections.defaultdict(list)
for d,pid,cu,ct in r: RX[d].append((p(ct),H(pid),cu))
json.dump({d:[(a.isoformat(),b,c) for a,b,c in v] for d,v in RX.items()},open("data/probe_rx.json","w"))
def cands(t,pre,post):
    s=p(t["start_at"]);e=p(t["end_at"])
    return [(a,b,c) for a,b,c in RX.get(t["doctor_uid"],[]) if s-dt.timedelta(minutes=pre)<=a<=e+dt.timedelta(minutes=post)]
for pre,post in [(2,2),(5,5),(10,10),(0,30)]:
    n=ok=uniq_ok=uniq=amb=none=0
    for x in cl:
        t=T.get(x["consult_uid"]);
        if not t or not t.get("doctor_uid"): continue
        n+=1; cs=cands(t,pre,post); ps={b for a,b,c in cs}
        truth=set(x["patient_keys"].split(","))
        if not ps: none+=1
        elif len(ps)==1:
            uniq+=1; uniq_ok+= ps<=truth
        else: amb+=1
        ok+= bool(ps&truth)
    print((pre,post),"n",n,"none",none,"unique",uniq,"unique_correct",uniq_ok,"ambiguous",amb,"truth_in_set",ok)
# unknowns
for pre,post in [(5,5),(10,10)]:
    cn=collections.Counter()
    for x in un:
        t=T.get(x["consult_uid"])
        if not t or not t.get("doctor_uid"): cn["no_tx"]+=1; continue
        cs=cands(t,pre,post); ps={b for a,b,c in cs}
        cn["none" if not ps else "unique" if len(ps)==1 else "amb"]+=1
        if cs and all(c for a,b,c in cs): cn["cands_all_have_other_consult_uid"]+=1
    print("unk",(pre,post),dict(cn))
