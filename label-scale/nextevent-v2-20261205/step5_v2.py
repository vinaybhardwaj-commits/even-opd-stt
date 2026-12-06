import json,os,sys,collections,datetime as dt,re
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import norm_ev as N
from nx import H,LAB
V=os.path.expanduser("~/oc/fable/nextevent-v2-20261205/")
NOW=dt.datetime(2026,12,4,18,0,tzinfo=dt.timezone(dt.timedelta(hours=5,minutes=30)))
IST=dt.timezone(dt.timedelta(hours=5,minutes=30))
def P(s):
    if not s: return None
    s=str(s).replace(" ","T")
    try: d=dt.datetime.fromisoformat(s)
    except Exception: 
        try: d=dt.datetime.fromisoformat(s[:19])
        except Exception: return None
    if d.tzinfo is None: d=d.replace(tzinfo=IST)
    return d.astimezone(IST)
def dateonly(d): return d.hour==0 and d.minute==0 and d.second==0
def is_before(ts,ca):   # strictly before consult_at
    return ts.date()<ca.date() if dateonly(ts) else ts<ca
def is_after2(ts,ca): return ts.date()>ca.date()
def is_after(ts,ca):    # on/after consult_at
    return ts.date()>=ca.date() if dateonly(ts) else ts>=ca
sel=json.load(open(V+"heldout_full.json"))
raw0=json.load(open(H+"raw_t0.json")); ev=json.load(open(H+"raw_events.json")); _a=json.load(open(V+"raw_events_add.json"))
for _k in ev: ev[_k]=ev[_k]+_a.get(_k,[])
LO=json.load(open(LAB+"linked_old.json"))["items"]
bm={}
cnt=collections.Counter()
for r in json.load(open(H+"brandmap_raw.json")):
    b=N._clean(r["b"]); 
    if not b: continue
    k=(b,r["g"])
    cnt[k]+=r["n"]
best={}
for (b,g),n in cnt.items():
    if b not in best or n>best[b][1]: best[b]=(g,n)
bm={b:g for b,(g,n) in best.items()}
ind={i["uid"]:i for i in raw0["ind"]}
# index events
def grp(rows,key): 
    d=collections.defaultdict(list)
    for r in rows: d[r[key]].append(r)
    return d
rx_by_pat=grp(ev["rx"],"patient"); meds_by=grp(ev["meds"],"rx"); inv_by=grp(ev["inv"],"rx"); ref_by=grp(ev["ref"],"rx")
dp=ev["dp"]; did_by_rx={d["presc_uid"]:d["did"] for d in dp}
dgs_by=grp(ev["dgs"],"did"); poms_by=grp(ev["poms"],"did")
bill_by=grp(ev["bill"],"uhid"); adm_by=grp(ev["adm"],"uhid"); appt_by=grp(ev["appt"],"uhid"); ot_by=grp(ev["ot"],"uhid"); kxrx_by=grp(ev["kxrx"],"uhid"); pharm_by=grp(ev["pharm"],"uhid"); sc_by=grp(ev["sc"],"individual_uid")
rawrx={r["uid"]:r for r in raw0["rx"]}
rmeds=grp(raw0["meds"],"rx"); rinv=grp(raw0["inv"],"rx"); rref=grp(raw0["ref"],"rx")
rdid={d["presc_uid"]:d["did"] for d in raw0["dp"]}; rpoms=grp(raw0["poms"],"did")
def rx_meds(uid,M):
    s=set()
    for m in M.get(uid,[]): s.update(N.drug_components(m["generic_name"],m["brand_name"],bm))
    return s
def surg_names(rec):
    out=[]
    try:
        for x in json.loads(rec or "[]"):
            nm=((x or {}).get("surgery_or_procedure") or {}).get("name")
            if nm: out.append(nm)
    except Exception: pass
    return out
def rx_dx(uid,dg_by,pm_by,did_map,icd_text=None):
    items=set()
    did=did_map.get(uid)
    for d in dg_by.get(did,[]):
        if d.get("diagnosis"): items.add(N.norm(d["diagnosis"])[:60])
    for p in pm_by.get(did,[]):
        if p.get("dx"): items.add(N.norm(p["dx"])[:60])
    return sorted(x for x in items if x)
def icds(r):
    v=r.get("icd")
    if not v: return []
    if isinstance(v,str):
        try: v=json.loads(v)
        except Exception: v=re.findall(r"[A-Z]\d{2}[\w.]*",v)
    return sorted({N.icd3(x) for x in v if N.icd3(x)})
def bill_events(b):
    """-> (kind,name,ts,patient_type,vid) list from a billing row (Sale only)"""
    if b["status"]!="Sale": return None
    return P(b["odt"])
hist=[];outs=[]
stat=collections.Counter()
for c in sel:
    u=c["consult_uid"]; pu=c["patient_uid"]; uh=c["uhid"]; ca=P(c["consult_at"]); own_rx=c["rx_uid"]
    i=ind.get(pu,{})
    age=None
    dob=P(i.get("dob")) if i.get("dob") else None
    if dob: age=round((ca-dob).days/365.25,1)
    elif i.get("unverified_yob"):
        try: age=ca.year-int(i["unverified_yob"])
        except Exception: pass
    # ------ pulse rx rows for the patient
    allrx=[r for r in rx_by_pat.get(pu,[]) if not r["is_draft"]]
    prior=[];later=[]
    for r in allrx:
        t=P(r["ts"])
        if r["consult_uid"]==u or r["uid"]==own_rx or t is None: continue
        (prior if t<ca else later).append((t,r))
    prior.sort(key=lambda x:x[0]); later.sort(key=lambda x:x[0])
    # ================= HISTORY =================
    H_dx=[];H_med=[];H_tests=[];H_proc=[];H_adm=[];visits=[]
    for t,r in prior:
        d=t.date().isoformat()
        visits.append(d)
        dx=rx_dx(r["uid"],dgs_by,poms_by,did_by_rx)
        ic=icds(r)
        if dx or ic: H_dx.append(dict(date=d,dx=dx,icd3=ic))
        ms=sorted(rx_meds(r["uid"],meds_by))
        if ms: H_med.append(dict(date=d,src="rx",drugs=ms))
        ts={N.test_canon(x["name"]) for x in inv_by.get(r["uid"],[]) if not x["nr"]}-{None}
        if ts: H_tests.append(dict(date=d,src="ordered",tests=sorted(ts)))
        for p in poms_by.get(did_by_rx.get(r["uid"]),[]):
            for nm in surg_names(p["rec"]):
                cl=N.classify(nm)
                if cl and cl[0]=="proc": H_proc.append(dict(date=d,src="advised",procedure=cl[1],name=nm[:80]))
    for k in kxrx_by.get(uh,[]):
        t=P(k["adt"])
        if t and is_before(t,ca):
            d=t.date().isoformat(); visits.append(d)
            if k["diagnosis"] or k["icd_code"]: H_dx.append(dict(date=d,dx=[N.norm(k["diagnosis"])[:60]] if k["diagnosis"] else [],icd3=[x for x in [N.icd3(k["icd_code"])] if x],src="kx"))
            if k["medication_name"]: H_med.append(dict(date=d,src="kx_rx",drugs=sorted(set(N.drug_components("",k["medication_name"],bm)))))
            if k["inv"]:
                tc=N.test_canon(k["inv"]); 
                if tc: H_tests.append(dict(date=d,src="kx_ordered",tests=[tc]))
    drugs_disp=[]
    for b in bill_by.get(uh,[]):
        if b["status"]!="Sale": continue
        t=P(b["odt"])
        if t is None or not is_before(t,ca): continue
        d=t.date().isoformat(); st=b["service_type"]
        if st=="Pharmacy" and b["pt"] in ("OP","ER"):
            cm=N.pharm_name_components(b["item"],bm)
            if cm: H_med.append(dict(date=d,src="dispensed",drugs=cm))
        elif st in ("Pathology","Radiology","Cardiology"):
            tc=N.test_canon(b["item"])
            if tc and tc!="other test": H_tests.append(dict(date=d,src="done",tests=[tc]))
        elif st in ("Surgery","IP Package","OP Package","Procedure"):
            pc=N.proc_class(b["item"])
            if pc and (st!="Procedure" or pc in ("dialysis","injection or block","excision or drainage","biopsy or fna")): H_proc.append(dict(date=d,src="billed",procedure=pc,name=b["item"][:80]))
        elif st=="OP Consultation": visits.append(d)
        if b["adt"]:
            ta=P(b["adt"])
            if ta and is_before(ta,ca): H_adm.append(dict(date=ta.date().isoformat(),src="billing"))
    for a in adm_by.get(uh,[]):
        t=P(a["adt"])
        if t and is_before(t,ca): H_adm.append(dict(date=t.date().isoformat(),src="ip_admission",type=a["admission_type"],dept=a["dept"]))
    for a in appt_by.get(uh,[]):
        t=P(a["adt"])
        if t and is_before(t,ca): visits.append(t.date().isoformat())
    for a in ot_by.get(uh,[]):
        t=P(a["ca"])
        if t and is_before(t,ca):
            pc=N.proc_class(a["surgery_name"])
            if pc: H_proc.append(dict(date=t.date().isoformat(),src="ot_note",procedure=pc,name=(a["surgery_name"] or "")[:80]))
    for s in sc_by.get(pu,[]):
        t=P(s["ca"])
        if t and is_before(t,ca) and s["status"]!="CANCELLED":
            pc=N.proc_class(s["procedure_name"])
            if pc: H_proc.append(dict(date=t.date().isoformat(),src="surgery_case",procedure=pc,name=(s["procedure_name"] or "")[:80],status=s["status"]))
    # dedupe adm
    seen=set(); H_adm2=[]
    for a in sorted(H_adm,key=lambda x:x["date"]):
        if a["date"] in seen: continue
        seen.add(a["date"]); H_adm2.append(a)
    # current medications = drugs in the last 120 days of history
    cur=set()
    for m in H_med:
        if (ca.date()-dt.date.fromisoformat(m["date"])).days<=120: cur.update(m["drugs"])
    cap=lambda L,n=60: sorted(L,key=lambda x:x["date"])[-n:]
    h=dict(consult_uid=u,patient_key=c["patient_key"],consult_at=c["consult_at"],age_years=age,sex=(i.get("gender") or None),
      prior_visit_dates=sorted(set(visits))[-25:],prior_diagnoses=cap(H_dx),prior_medications=cap(H_med),current_medications_120d=sorted(cur),
      prior_tests=cap(H_tests),prior_procedures_surgeries=cap(H_proc),prior_admissions=H_adm2[-15:])
    # leakage assertion
    for sect in ("prior_diagnoses","prior_medications","prior_tests","prior_procedures_surgeries","prior_admissions"):
        for e in h[sect]: assert e["date"]<=ca.date().isoformat(),(u,sect,e)
    hist.append(h)
    # ================= OUTCOMES =================
    # ---- T0 from this consult's signed Rx
    dr=set(); 
    dr|=rx_meds(own_rx,rmeds)
    for t in LO[u]["terms"]:
        if "signed_text" in t["sources"]:
            for a in t["aliases"][:1]: dr.update(N.drug_components(a,"",bm))
    tests=set(); procs=set(); 
    for x in rinv.get(own_rx,[]):
        if x["nr"]: continue
        tc=N.test_canon(x["name"]); 
        if tc: tests.add(tc)
    surg_flag=False
    for p in rpoms.get(rdid.get(own_rx),[]):
        if p["rs"]: surg_flag=True
        for nm in surg_names(p["rec"]):
            cl=N.classify(nm)
            if cl: (procs if cl[0]=="proc" else tests).add(cl[1])
            elif nm: procs.add("other surgery")
    refs={N.spec_norm(x["name"]) for x in rref.get(own_rx,[]) if x["name"]}
    rr=rawrx[own_rx]
    t0=dict(drug=sorted(dr),test=sorted(tests),procedure=sorted(procs),referral=sorted(refs),admission=bool(rr["adm"]),surgery_flag=surg_flag,
            n_other_tests=sum(1 for x in rinv.get(own_rx,[]) if not x["nr"] and N.test_canon(x["name"])=="other test"))
    # ---- T1
    end=min(ca+dt.timedelta(days=90),NOW); fu=(end-ca).days
    ev1=collections.defaultdict(dict)   # type -> name -> first days
    def add(tp,name,t,src):
        dd=max(1,(t.date()-ca.date()).days)
        cur=ev1[tp].get(name)
        if cur is None or dd<cur["days"]: ev1[tp][name]=dict(days=dd,src=src)
    for t,r in later:
        if t>end or t.date()<=ca.date(): continue
        for g in rx_meds(r["uid"],meds_by): add("drug",g,t,"later_rx")
    for b in bill_by.get(uh,[]):
        if b["status"]!="Sale": continue
        t=P(b["odt"])
        if t is None or not is_after2(t,ca) or t>end: continue
        st=b["service_type"]
        if st=="Pharmacy" and b["pt"] in ("OP","ER"):
            for g in N.pharm_name_components(b["item"],bm): add("drug",g,t,"dispensed")
        elif st in ("Pathology","Radiology","Cardiology"):
            tc=N.test_canon(b["item"])
            if tc and tc!="other test": add("test",tc,t,"done")
        elif st in ("Surgery","IP Package","OP Package","Procedure"):
            pc=N.proc_class(b["item"])
            if pc and (st!="Procedure" or pc in ("dialysis","injection or block","excision or drainage","biopsy or fna")): add("procedure",pc,t,"billed")
        if b["adt"]:
            ta=P(b["adt"])
            if ta and is_after2(ta,ca) and ta<=end: add("admission","ip_admission",ta,"billing")
    for k in pharm_by.get(uh,[]):
        if k["cb"] or (k["pt"] and k["pt"] not in ("OP","ER","Out Patient")): 
            if k["pt"] not in ("OP","ER"): continue
        try: items=json.loads(k["items"] or "[]")
        except Exception: items=[]
        for it in items:
            if it.get("item_type")!="drug" or it.get("order_status") not in ("Sale",None): continue
            t=P(it.get("order_date_time") or k["tdt"])
            if t is None or not is_after2(t,ca) or t>end: continue
            for g in N.pharm_name_components(it.get("service_name"),bm): add("drug",g,t,"dispensed")
    for a in adm_by.get(uh,[]):
        t=P(a["adt"])
        if t and is_after2(t,ca) and t<=end: add("admission","ip_admission",t,"ip_admissions")
    for a in ot_by.get(uh,[]):
        t=P(a["ca"])
        if t and is_after2(t,ca) and t<=end:
            pc=N.proc_class(a["surgery_name"])
            if pc: add("procedure",pc,t,"ot_note")
    # later orders (not scored in T1 tests)
    ordered_later=set()
    for t,r in later:
        if t<=end:
            for x in inv_by.get(r["uid"],[]):
                if not x["nr"]:
                    tc=N.test_canon(x["name"])
                    if tc and tc!="other test": ordered_later.add(tc)
    # next visit
    nv=None
    cands=[]
    for t,r in later:
        if t.date()>ca.date(): cands.append((t,"rx",r))
    for b in bill_by.get(uh,[]):
        if b["service_type"]=="OP Consultation" and b["status"]=="Sale":
            t=P(b["odt"])
            if t and t.date()>ca.date(): cands.append((t,"kx_bill",None))
    for a in appt_by.get(uh,[]):
        t=P(a["adt"])
        if t and t.date()>ca.date(): cands.append((t,"kx_appt",None))
    cands=[x for x in cands if x[0]<=end]; cands.sort(key=lambda x:x[0])
    t1_next=None
    if cands:
        t,src,r=cands[0]
        dxs=[];ic=[]
        if r is not None:
            dxs=rx_dx(r["uid"],dgs_by,poms_by,did_by_rx); ic=icds(r)
        else:
            # same-day pulse rx for next KX visit, if any
            for t2,r2 in later:
                if t2.date()==t.date(): dxs=rx_dx(r2["uid"],dgs_by,poms_by,did_by_rx); ic=icds(r2); break
        t1_next=dict(days=(t.date()-ca.date()).days,src=src,dx=dxs,icd3=ic)
    kxlinked=bool(bill_by.get(uh) or adm_by.get(uh) or appt_by.get(uh) or pharm_by.get(uh) or ot_by.get(uh))
    t1=dict(window_days=fu,kx_linked=kxlinked,
        drug={k:v for k,v in sorted(ev1["drug"].items())},test={k:v for k,v in sorted(ev1["test"].items())},
        procedure={k:v for k,v in sorted(ev1["procedure"].items())},admission=ev1["admission"].get("ip_admission"),
        next_visit=t1_next,tests_ordered_later=sorted(ordered_later),
        surgery_cases=[dict(status=s["status"],procedure=N.proc_class(s["procedure_name"]),created=s["ca"][:10]) for s in sc_by.get(pu,[]) if P(s["ca"]) and is_after2(P(s["ca"]),ca)])
    hd=set()
    for m in H_med: hd.update(m["drugs"])
    t1["drug_all"]=t1["drug"]; t1["drug"]={k:v for k,v in t1["drug_all"].items() if k not in dr and k not in hd}
    esc=[v["days"] for v in t1["procedure"].values()]+([t1["admission"]["days"]] if t1["admission"] else [])
    t1["escalation"]=dict(yes=bool(esc),days=min(esc) if esc else None)
    t1["kx_pre"]=c["kx_pre"]
    outs.append(dict(consult_uid=u,patient_key=c["patient_key"],consult_at=c["consult_at"],T0=t0,T1=t1))
    stat["n"]+=1

with open(V+"history.jsonl","w") as f:
    for h in hist: f.write(json.dumps(h)+"\n")
with open(V+"outcomes.jsonl","w") as f:
    for o in outs: f.write(json.dumps(o)+"\n")
os.chmod(V+"history.jsonl",0o600); os.chmod(V+"outcomes.jsonl",0o600)
# coverage summary
n=len(outs)
def pct(x): return "%.1f%%"%(100*x/n)
anyT1=lambda o: bool(o["T1"]["drug"] or o["T1"]["test"] or o["T1"]["procedure"] or o["T1"]["admission"] or o["T1"]["next_visit"])
print("consults",n,"any T1",pct(sum(anyT1(o) for o in outs)))
for k in ("drug","drug_all","test","procedure"): print("T1",k,pct(sum(1 for o in outs if o["T1"][k])))
print("T1 escalation",pct(sum(1 for o in outs if o["T1"]["escalation"]["yes"])),"kx_pre",pct(sum(1 for o in outs if o["T1"]["kx_pre"])))
print("T1 admission",pct(sum(1 for o in outs if o["T1"]["admission"])),"next_visit",pct(sum(1 for o in outs if o["T1"]["next_visit"])),"kx_linked",pct(sum(1 for o in outs if o["T1"]["kx_linked"])))
for k in ("drug","test","procedure","referral"): print("T0",k,pct(sum(1 for o in outs if o["T0"][k])))
print("T0 admission",pct(sum(1 for o in outs if o["T0"]["admission"])),"surg_flag",pct(sum(1 for o in outs if o["T0"]["surgery_flag"])))
print("followup days min/median",min(o["T1"]["window_days"] for o in outs),sorted(o["T1"]["window_days"] for o in outs)[n//2])
print("history nonempty:",{k:pct(sum(1 for h in hist if h[k])) for k in ("prior_visit_dates","prior_diagnoses","prior_medications","prior_tests","prior_procedures_surgeries","prior_admissions")})
print("age avail",pct(sum(1 for h in hist if h["age_years"] is not None)))
