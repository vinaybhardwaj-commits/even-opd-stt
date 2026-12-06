# refuter: re-run frozen interpreter (saaras condition) on 10 consults x 2. Writes only to refute dir.
import os,sys,json,collections,random,time,re
H="/home/eta/oc/fable/nextevent-20261205/"; R="/home/eta/oc/fable/refute-nextevent-20261205/"
sys.path.insert(0,H); import norm_ev as N
import boto3; from botocore.config import Config
MODEL="global.anthropic.claude-sonnet-5-5"
SYSTEM=open(H+"interpret_prompt.txt").read().replace("{{TESTS}}",", ".join(N.TEST_NAMES)).replace("{{PROCS}}",", ".join(N.PROC_NAMES))
sel=json.load(open(H+"heldout_full.json")); hist={json.loads(l)["consult_uid"]:json.loads(l) for l in open(H+"history.jsonl")}
def tx(segs):
    segs=sorted(segs,key=lambda s:(s.get("t0_ms") or 0)); base=segs[0].get("t0_ms") or 0 if segs else 0; o=[]
    for s in segs:
        t=s.get("text","").strip()
        if not t: continue
        if s.get("t0_ms") is not None:
            x=max(0,int((s["t0_ms"]-base)/1000)); o.append("[%d:%02d] S%s: %s"%(x//60,x%60,s.get("speaker","?"),t))
        else: o.append("S%s: %s"%(s.get("speaker","?"),t))
    return "\n".join(o)
def clip(t,n=70000): return t if len(t)<=n else t[:n//2]+"\n[... middle of transcript omitted for length ...]\n"+t[-n//2:]
def user(c):
    h=dict(hist[c["consult_uid"]]); h.pop("consult_uid",None); h.pop("patient_key",None)
    return "\n\n".join(["PATIENT HISTORY (strictly before this consultation):\n"+json.dumps(h,ensure_ascii=False),"CONSULTATION SOURCE: TRANSCRIPT\n"+clip(tx(json.load(open(c["saaras"]))["segments"]))])
# fidelity check: the reconstructed prompt must equal the builder's for the 10 consults? (builder did not save prompts) -> check by token count vs spend.jsonl
random.seed(5150); pick=random.sample(sel,10)
br=boto3.Session(profile_name="bedrock",region_name="ap-south-1").client("bedrock-runtime",config=Config(read_timeout=300,retries={"max_attempts":2,"mode":"standard"}))
os.makedirs(R+"rerun1/saaras",exist_ok=True); os.makedirs(R+"rerun2/saaras",exist_ok=True)
calls=0
for rep in ("rerun1","rerun2"):
    for c in pick:
        u=c["consult_uid"]; fn=R+rep+"/saaras/"+u+".json"
        if os.path.exists(fn): continue
        if calls>=20: sys.exit("cap")
        calls+=1
        o=br.converse(modelId=MODEL,system=[{"text":SYSTEM}],messages=[{"role":"user","content":[{"text":user(c)}]}],inferenceConfig={"maxTokens":6000})
        txt="".join(b["text"] for b in o["output"]["message"]["content"] if "text" in b)
        t=re.sub(r"^```(?:json)?","",txt.strip()).strip(); t=re.sub(r"```$","",t).strip()
        try: parsed=json.loads(t[t.find("{"):t.rfind("}")+1]); ok=True
        except Exception: parsed=None; ok=False
        json.dump(dict(consult_uid=u,ok=ok,parsed=parsed,usage=o["usage"]),open(fn,"w"))
        open(R+"spend_refute.jsonl","a").write(json.dumps(dict(rep=rep,consult_uid=u,tin=o["usage"]["inputTokens"],tout=o["usage"]["outputTokens"]))+"\n")
        print(rep,u,ok,o["usage"]["inputTokens"],flush=True)
print("calls",calls)
