"""usage: run_interp_v2.py ENGINE [--runs 3] [--workers K] [--limit N]
ENGINE: floor | ceiling | saaras | saaras_rx | mini.  3 runs per consult, resumable, every attempt logged in attempts.jsonl."""
import os,sys,json,re,time,threading,collections,argparse
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import norm_ev as N
import boto3
from botocore.config import Config
V=os.path.expanduser("~/oc/fable/sttft-v2-20261205/evalrun/"); V1=os.path.expanduser("~/oc/fable/nextevent-20261205/")
MODEL="global.anthropic.claude-sonnet-5-5"
USD_INR=85.0; P_IN,P_OUT,P_CW,P_CR=3.0,15.0,3.75,0.30   # ASSUMED USD per M tokens (unverified)
STOP_INR=23000.0
ap=argparse.ArgumentParser(); ap.add_argument("engine"); ap.add_argument("--runs",type=int,default=3); ap.add_argument("--workers",type=int,default=6); ap.add_argument("--limit",type=int,default=0)
a=ap.parse_args()
sel=json.load(open(V+"heldout_full.json"))
hist={json.loads(l)["consult_uid"]:json.loads(l) for l in open(V+"history.jsonl")}
raw0=json.load(open(V1+"raw_t0.json"))
SYSTEM=open(V+"interpret_prompt.txt").read().replace("{{TESTS}}",", ".join(N.TEST_NAMES)).replace("{{PROCS}}",", ".join(N.PROC_NAMES))
import collections as C
def grp(rows,key):
    d=C.defaultdict(list)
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
def mmss(s): s=max(0,int(s)); return "%d:%02d"%(s//60,s%60)
def tx_from_segments(segs):
    out=[]
    if segs and "t0_ms" in segs[0]:
        segs=sorted(segs,key=lambda s:s.get("t0_ms") or 0); base=segs[0].get("t0_ms") or 0
        for s in segs:
            t=(s.get("text") or "").strip()
            if t: out.append("[%s] S%s: %s"%(mmss((s["t0_ms"]-base)/1000),s.get("speaker","?"),t))
    else:
        for s in sorted(segs,key=lambda s:s.get("start") or 0):
            t=re.sub(r"\s*\n\s*"," ",(s.get("text") or "")).strip()
            if t: out.append("[%s] %s"%(mmss(s.get("start") or 0),t))
    return "\n".join(out)
EMPTY="[the transcript is empty: no speech-to-text output is available for this consultation]"
def clip(t,n=70000): return t if len(t)<=n else t[:n//2]+"\n[... middle of transcript omitted for length ...]\n"+t[-n//2:]
def saaras_tx(c):
    if not c["saaras"]: return EMPTY
    try: return tx_from_segments(json.load(open(c["saaras"]))["segments"]) or EMPTY
    except Exception: return EMPTY
def saaras_fill_tx(c):
    # Saaras v4 as is; where the consult has no v4 track, the saarasfill-20261205 track (status ok, last manifest row wins, non-empty text)
    if c["saaras"]: return saaras_tx(c)
    F=os.path.expanduser("~/oc/fable/saarasfill-20261205/"); st={}
    for ln in list(open(F+"manifest.tsv"))[1:]:
        f=ln.rstrip("\n").split("\t"); st[f[0]]=f[5]
    p=F+"tx/%s.json"%c["consult_uid"]
    if st.get(c["consult_uid"])!="ok" or not os.path.exists(p): return EMPTY
    try: return tx_from_segments(json.load(open(p))["segments"]) or EMPTY
    except Exception: return EMPTY
def mini_tx(c):
    p=V1+"mini_tx/%s.json"%c["consult_uid"]
    if not os.path.exists(p): return None
    return tx_from_segments(json.load(open(p))["segments"]) or EMPTY
def build_user(c):
    h=dict(hist[c["consult_uid"]]); h.pop("consult_uid",None); h.pop("patient_key",None)
    parts=["PATIENT HISTORY (strictly before this consultation):\n"+json.dumps(h,ensure_ascii=False)]
    e=a.engine
    if e=="floor": parts.append("CONSULTATION SOURCE: no transcript is available. Predict from the history alone.")
    elif e=="ceiling": parts.append("CONSULTATION SOURCE: the doctor's written note of this consultation (below). There is no transcript.\n"+rx_text(c["rx_uid"]))
    elif e=="saaras": parts.append("CONSULTATION SOURCE: TRANSCRIPT\n"+clip(saaras_tx(c)))
    elif e=="saaras_rx": parts.append("CONSULTATION SOURCE: TRANSCRIPT\n"+clip(saaras_tx(c))+"\n\nAND the doctor's written note of the same consultation:\n"+rx_text(c["rx_uid"]))
    elif e in ("ft_v2_nohint","ft_v2_hint","mini_ctc_base"):
        p=os.path.expanduser("~/oc/fable/sttft-v2-20261205/data/ft_tx/%s/%s.json"%({"ft_v2_nohint":"nohint","ft_v2_hint":"hint","mini_ctc_base":"ctcbase"}[e],c["consult_uid"]))
        if not os.path.exists(p): return None
        t=tx_from_segments(json.load(open(p))["segments"]) or EMPTY
        parts.append("CONSULTATION SOURCE: TRANSCRIPT\n"+clip(t))
    elif e=="saaras_fill":
        parts.append("CONSULTATION SOURCE: TRANSCRIPT\n"+clip(saaras_fill_tx(c)))
    elif e=="mini":
        t=mini_tx(c)
        if t is None: return None
        parts.append("CONSULTATION SOURCE: TRANSCRIPT\n"+clip(t))
    return "\n\n".join(parts)
br=boto3.Session(profile_name="bedrock",region_name="ap-south-1").client("bedrock-runtime",config=Config(read_timeout=300,retries={"max_attempts":2,"mode":"standard"}))
OUT=V+"outputs/%s/"%a.engine
LEDGER=V+"spend.jsonl"; ATT=V+"attempts.jsonl"; lock=threading.Lock()
def spent():
    t=0.0
    try:
        for l in open(LEDGER): t+=json.loads(l)["inr"]
    except FileNotFoundError: pass
    return t
SP=[spent()]
def parse(txt):
    t=txt.strip(); t=re.sub(r"^```(?:json)?","",t).strip(); t=re.sub(r"```$","",t).strip()
    i=t.find("{"); j=t.rfind("}"); return json.loads(t[i:j+1])
def log(**k):
    with lock: open(ATT,"a").write(json.dumps(dict(k,ts=time.time(),engine=a.engine))+"\n")
def one(c):
    u=c["consult_uid"]; user=None; res=[]
    for k in range(1,a.runs+1):
        d=OUT+"run%d/"%k; os.makedirs(d,exist_ok=True); fn=d+u+".json"
        if os.path.exists(fn):
            try:
                if json.load(open(fn)).get("ok"): res.append("cached"); continue
            except Exception: pass
        if user is None:
            user=build_user(c)
            if user is None: return ["no_input"]
        with lock:
            if SP[0]>=STOP_INR: res.append("spend_stop"); continue
        st="fail"
        for att in range(1,5):
            try:
                t0=time.time()
                o=br.converse(modelId=MODEL,system=[{"text":SYSTEM}],messages=[{"role":"user","content":[{"text":user},{"cachePoint":{"type":"default"}}]}],inferenceConfig={"maxTokens":6000})
                txt="".join(b["text"] for b in o["output"]["message"]["content"] if "text" in b); us=o["usage"]
                inr=(us["inputTokens"]*P_IN+us["outputTokens"]*P_OUT+us.get("cacheWriteInputTokens",0)*P_CW+us.get("cacheReadInputTokens",0)*P_CR)/1e6*USD_INR
                with lock:
                    SP[0]+=inr; open(LEDGER,"a").write(json.dumps(dict(engine=a.engine,run=k,consult_uid=u,tin=us["inputTokens"],tout=us["outputTokens"],cw=us.get("cacheWriteInputTokens",0),cr=us.get("cacheReadInputTokens",0),inr=inr,ts=time.time()))+"\n")
                try: parsed=parse(txt); ok=True
                except Exception as e: parsed=None; ok=False
                log(consult_uid=u,run=k,attempt=att,outcome="ok" if ok else "parse_fail",stop=o.get("stopReason"))
                if ok:
                    json.dump(dict(consult_uid=u,engine=a.engine,run=k,model=MODEL,ok=True,parsed=parsed,usage=us,secs=round(time.time()-t0,1)),open(fn,"w")); st="ok"; break
            except Exception as e:
                log(consult_uid=u,run=k,attempt=att,outcome="error:"+type(e).__name__+" "+str(e)[:80]); time.sleep(4*att)
        if st!="ok": json.dump(dict(consult_uid=u,engine=a.engine,run=k,ok=False),open(fn,"w"))
        res.append(st)
    return res
todo=sel[:a.limit] if a.limit else sel
cnt=C.Counter(); t0=time.time()
with ThreadPoolExecutor(a.workers) as ex:
    for i,r in enumerate(ex.map(one,todo)):
        for x in r: cnt[x]+=1
        if (i+1)%25==0: print(i+1,dict(cnt),"spent_inr=%.0f"%SP[0],"%.0fs"%(time.time()-t0),flush=True)
print("DONE",dict(cnt),"spent_inr=%.0f"%SP[0],flush=True)
