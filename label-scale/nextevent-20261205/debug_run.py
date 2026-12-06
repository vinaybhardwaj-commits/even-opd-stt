"""usage: run_interp.py ENGINE [--limit N] [--workers K]
ENGINE: floor | ceiling | saaras | <name> (reads engines/<name>/<consult_uid>.txt or .json {segments:[{t0_ms|t,speaker,text}]} )"""
import os,sys,json,re,time,threading,collections,argparse,html
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import norm_ev as N
import boto3
from botocore.config import Config
H=os.path.expanduser("~/oc/fable/nextevent-20261205/")
MODEL="global.anthropic.claude-sonnet-5-5"
PRICE_IN,PRICE_OUT,USD_INR=3.0,15.0,85.0   # USD per M tokens, ASSUMED (unverified); ledger keeps raw tokens
CAP_INR=15000.0; STOP_INR=13500.0
ap=argparse.ArgumentParser(); ap.add_argument("engine"); ap.add_argument("--limit",type=int,default=0); ap.add_argument("--workers",type=int,default=6)
a=ap.parse_args()
sel=json.load(open(H+"heldout_full.json"))
hist={json.loads(l)["consult_uid"]:json.loads(l) for l in open(H+"history.jsonl")}
raw0=json.load(open(H+"raw_t0.json"))
SYSTEM=open(H+"interpret_prompt.txt").read().replace("{{TESTS}}",", ".join(N.TEST_NAMES)).replace("{{PROCS}}",", ".join(N.PROC_NAMES))
def grp(rows,key):
    d=collections.defaultdict(list)
    for r in rows: d[r[key]].append(r)
    return d
meds=grp(raw0["meds"],"rx"); inv=grp(raw0["inv"],"rx"); ref=grp(raw0["ref"],"rx"); rx={r["uid"]:r for r in raw0["rx"]}
dp={d["presc_uid"]:d["did"] for d in raw0["dp"]}; poms=grp(raw0["poms"],"did")
def rx_text(uid):
    r=rx[uid]; L=["SIGNED PRESCRIPTION / ORDERS OF THIS CONSULTATION (doctor's written record)"]
    ms=[]
    for m in meds.get(uid,[]):
        ms.append(" ".join(x for x in [m["brand_name"] and "%s"%m["brand_name"],m["generic_name"] and "(%s)"%m["generic_name"],m["strength"],m["dosage"],m["frequency"],m["duration"]] if x))
    L.append("Medicines: "+("; ".join(ms) if ms else "none recorded"))
    L.append("Investigations: "+("; ".join(i["name"] for i in inv.get(uid,[]) if i["name"] and not i["nr"]) or "none"))
    L.append("Referrals: "+("; ".join(i["name"] for i in ref.get(uid,[]) if i["name"]) or "none"))
    sg=[]
    for p in poms.get(dp.get(uid),[]):
        for nm in re.findall(r'"name": "([^"]+)"',p["rec"] or ""): sg.append(nm)
    L.append("Surgery or procedure advised: "+("; ".join(sg) if sg else "none"))
    L.append("Admission advised: "+("yes" if r["adm"] else "no"))
    try: pt=" ".join(N.strip_html(x.get("management_plan","")) for x in json.loads(r["pom"] or "[]"))
    except Exception: pt=N.strip_html(r["pom"] or "")
    L.append("Plan of management text: "+re.sub(r"\s+"," ",pt).strip()[:3000])
    return "\n".join(L)
def fmt_ts(ms0,base):
    s=max(0,int((ms0-base)/1000)); return "%d:%02d"%(s//60,s%60)
def transcript_from_segments(segs):
    segs=sorted(segs,key=lambda s:(s.get("t0_ms") or 0))
    base=segs[0].get("t0_ms") or 0 if segs else 0
    out=[]
    for s in segs:
        t=s.get("text","").strip()
        if not t: continue
        if s.get("t0_ms") is not None: out.append("[%s] S%s: %s"%(fmt_ts(s["t0_ms"],base),s.get("speaker","?"),t))
        else: out.append("S%s: %s"%(s.get("speaker","?"),t))
    return "\n".join(out)
def get_transcript(c):
    u=c["consult_uid"]
    if a.engine=="saaras":
        d=json.load(open(c["saaras"])); return transcript_from_segments(d["segments"])
    p=H+"engines/%s/%s"%(a.engine,u)
    if os.path.exists(p+".txt"): return open(p+".txt").read()
    if os.path.exists(p+".json"):
        d=json.load(open(p+".json")); return transcript_from_segments(d["segments"])
    return None
def clip(t,n=70000):
    return t if len(t)<=n else t[:n//2]+"\n[... middle of transcript omitted for length ...]\n"+t[-n//2:]
def build_user(c):
    h=dict(hist[c["consult_uid"]]); h.pop("consult_uid",None); h.pop("patient_key",None)
    parts=["PATIENT HISTORY (strictly before this consultation):\n"+json.dumps(h,ensure_ascii=False)]
    if a.engine=="floor": parts.append("CONSULTATION SOURCE: no transcript is available. Predict from the history alone.")
    elif a.engine=="ceiling": parts.append("CONSULTATION SOURCE: the doctor's written note of this consultation (below). There is no transcript.\n"+rx_text(c["rx_uid"]))
    else:
        t=get_transcript(c)
        if t is None: return None
        parts.append("CONSULTATION SOURCE: TRANSCRIPT\n"+clip(t))
    return "\n\n".join(parts)
cfg=Config(read_timeout=300,retries={"max_attempts":2,"mode":"standard"})
br=boto3.Session(profile_name="bedrock",region_name="ap-south-1").client("bedrock-runtime",config=cfg)
OUT=H+"outputs/%s/"%a.engine; os.makedirs(OUT,exist_ok=True)
LEDGER=H+"spend.jsonl"; lock=threading.Lock()
def spent():
    t=0.0
    try:
        for l in open(LEDGER): t+=json.loads(l)["inr"]
    except FileNotFoundError: pass
    return t
SP=[spent()]
def parse(txt):
    t=txt.strip(); t=re.sub(r"^```(?:json)?","",t).strip(); t=re.sub(r"```$","",t).strip()
    i=t.find("{"); j=t.rfind("}")
    return json.loads(t[i:j+1])
def one(c):
    u=c["consult_uid"]; fn=OUT+u+".json"
    if os.path.exists(fn):
        try:
            if json.load(open(fn)).get("ok"): return "cached"
        except Exception: pass
    user=build_user(c)
    if user is None: return "no_transcript"
    with lock:
        if SP[0]>=STOP_INR: return "spend_stop"
    last=None
    for attempt in range(4):
        try:
            t0=time.time()
            o=br.converse(modelId=MODEL,system=[{"text":SYSTEM}],messages=[{"role":"user","content":[{"text":user}]}],inferenceConfig={"maxTokens":6000})
            txt="".join(b["text"] for b in o["output"]["message"]["content"] if "text" in b); us=o["usage"]
            inr=(us["inputTokens"]*PRICE_IN+us["outputTokens"]*PRICE_OUT)/1e6*USD_INR
            with lock:
                SP[0]+=inr
                open(LEDGER,"a").write(json.dumps(dict(engine=a.engine,consult_uid=u,tin=us["inputTokens"],tout=us["outputTokens"],inr=inr,ts=time.time()))+"\n")
            try: parsed=parse(txt); ok=True
            except Exception as e: parsed=None; ok=False; last="parse "+str(e)[:80]
            json.dump(dict(consult_uid=u,engine=a.engine,model=MODEL,ok=ok,parsed=parsed,raw=txt if not ok else None,usage=us,secs=round(time.time()-t0,1),stop=o.get("stopReason")),open(fn,"w"))
            if ok: return "ok"
        except Exception as e:
            last=type(e).__name__+" "+str(e)[:100]; time.sleep(5*(attempt+1))
    return "fail:"+str(last)
todo=sel[:a.limit] if a.limit else sel
res=collections.Counter(); t0=time.time()
with ThreadPoolExecutor(a.workers) as ex:
    for i,r in enumerate(ex.map(one,todo)):
        res[r.split(":")[0]]+=1; (print(r,flush=True) if r.startswith("fail") else None)
        if (i+1)%25==0: print(i+1,dict(res),"spent_inr=%.0f"%SP[0],"%.0fs"%(time.time()-t0),flush=True)
print("DONE",dict(res),"spent_inr=%.0f"%SP[0],flush=True)
