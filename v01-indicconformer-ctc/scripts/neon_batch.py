"""Vertex BATCH (project clinical-infra, location global, model gemini-4-neon, bucket gs://clinical-infra-eta-labels/v2/). usage: neon_batch.py upload|mk|submit|poll|collect"""
import os,sys,json,re,time,random,subprocess,urllib.request,urllib.error,glob
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from common import W
PROJECT="clinical-infra"; BUCKET="gs://clinical-infra-eta-labels/v2"; MODEL="gemini-4-neon"; LOC="global"
GC=os.path.expanduser("~/google-cloud-sdk/bin/gcloud"); ENV=dict(os.environ,CLOUDSDK_ACTIVE_CONFIG_NAME="evenprod",PYTHONDONTWRITEBYTECODE="1")
USD_INR=85.0; PRICE=(3.0,15.0); BATCH_FACTOR=0.5; CAP_INR=15000.0
def gc(a,timeout=900): return subprocess.run([GC]+a+["--project="+PROJECT],env=ENV,capture_output=True,text=True,timeout=timeout)
def token(): return subprocess.check_output([GC,"auth","print-access-token"],env=ENV,text=True,timeout=90).strip()
def api(method,url,body=None):
    req=urllib.request.Request(url,method=method,data=json.dumps(body).encode() if body is not None else None,headers={"Authorization":"Bearer "+token(),"Content-Type":"application/json"})
    try: return json.load(urllib.request.urlopen(req,timeout=120))
    except urllib.error.HTTPError as e: raise SystemExit("HTTP %s %s"%(e.code,e.read().decode()[:600]))
BASE="https://aiplatform.googleapis.com"
JOBS=W+"data/neon_jobs.json"; SPEND=W+"data/neon_spend.jsonl"; RAW=W+"data/neon_raw.jsonl"
def jobs():
    try: return json.load(open(JOBS))
    except Exception: return {}
cmd=sys.argv[1]
ws=[json.loads(l) for l in open(W+"data/windows.jsonl")]; H=json.load(open(W+"data/windows_hints.json"))
if cmd=="upload":
    r=gc(["storage","cp","-r",W+"data/win_audio/*",BUCKET+"/audio/"]); print("upload rc",r.returncode,r.stderr[-300:])
elif cmd=="mk":
    P=open(W+"scripts/neon_prompt.txt").read(); rng=random.Random(7); n_tok=0
    done=set()
    if os.path.exists(RAW):
        for l in open(RAW):
            o=json.loads(l)
            if o["ok"]: done.add(o["wid"])
    todo=[w for w in ws if w["wid"] not in done]
    est_in=len(todo)*(2200); est_out=len(todo)*400                       # 1.3x margin below
    est=(est_in*PRICE[0]+est_out*PRICE[1])/1e6*BATCH_FACTOR*USD_INR*1.3
    print("windows to send",len(todo),"est INR %.0f"%est)
    spent=sum(json.loads(l).get("inr",0) for l in open(SPEND)) if os.path.exists(SPEND) else 0.0
    assert spent+est<=CAP_INR,"CAP GUARD"
    p=W+"data/neon_in.jsonl"
    with open(p,"w") as f:
        for w in todo:
            h=H[w["uid"]]; terms=list(h["terms"])+list(h["canaries"]); rng.shuffle(terms)
            prompt=P.replace("{{TERMS}}",json.dumps(terms,ensure_ascii=False,indent=0))
            f.write(json.dumps({"request":{"contents":[{"role":"user","parts":[{"fileData":{"mimeType":"audio/mp3","fileUri":"%s/audio/%s.mp3"%(BUCKET,w["wid"])}},{"text":prompt}]}],"generationConfig":{"temperature":0,"maxOutputTokens":32768}}})+"\n")
    a=len(jobs())+1; name="v2_%d"%a; r=gc(["storage","cp",p,"%s/runs/%s/in.jsonl"%(BUCKET,name)]); print(name,"upload rc",r.returncode)
elif cmd=="submit":
    a=len(jobs())+1; name="v2_%d"%a
    body={"displayName":"eta-v2neon-"+name,"model":"publishers/google/models/"+MODEL,"inputConfig":{"instancesFormat":"jsonl","gcsSource":{"uris":["%s/runs/%s/in.jsonl"%(BUCKET,name)]}},"outputConfig":{"predictionsFormat":"jsonl","gcsDestination":{"outputUriPrefix":"%s/runs/%s/out/"%(BUCKET,name)}}}
    r=api("POST","%s/v1/projects/%s/locations/%s/batchPredictionJobs"%(BASE,PROJECT,LOC),body)
    J=jobs(); J[name]={"name":r["name"],"submitted":time.strftime("%FT%T"),"collected":False}; json.dump(J,open(JOBS,"w")); print("submitted",name,r.get("state"))
elif cmd=="poll":
    J=jobs(); k=sorted(J,key=lambda x:int(x.split("_")[1]))[-1]; r=api("GET","%s/v1/%s"%(BASE,J[k]["name"])); print(k,r.get("state"),r.get("completionStats"),r.get("error"))
elif cmd=="collect":
    J=jobs(); k=sorted(J,key=lambda x:int(x.split("_")[1]))[-1]
    ls=gc(["storage","ls","-r","%s/runs/%s/out/"%(BUCKET,k)]); files=[x for x in ls.stdout.split() if x.endswith(".jsonl")]; rows=[]
    for fn in files:
        for l in gc(["storage","cat",fn],timeout=900).stdout.splitlines():
            if not l.strip(): continue
            o=json.loads(l)
            try: uri=o["request"]["contents"][0]["parts"][0]["fileData"]["fileUri"]
            except Exception: continue
            wid=uri.rsplit("/",1)[1][:-4]; rec={"wid":wid,"ok":False,"text":None,"tin":0,"tout":0,"err":"","job":k}
            resp=o.get("response") or {}; u=resp.get("usageMetadata",{}); rec["tin"]=u.get("promptTokenCount",0); rec["tout"]=u.get("candidatesTokenCount",0)+u.get("thoughtsTokenCount",0)
            if o.get("status"): rec["err"]="status:"+str(o["status"])[:200]
            else:
                c=(resp.get("candidates") or [{}])[0]; text="".join(p.get("text","") for p in (c.get("content") or {}).get("parts",[]) if not p.get("thought"))
                t=re.sub(r"^```(?:json)?","",text.strip()).strip(); t=re.sub(r"```$","",t).strip()
                try:
                    j=json.loads(t[t.find("{"):t.rfind("}")+1]); rec["text"]=str(j.get("text","")).strip(); rec["ok"]=True
                except Exception as e: rec["err"]="bad_json "+repr(e)[:100]; rec["raw"]=text[:300]
            rows.append(rec)
    with open(RAW,"a") as f:
        for r in rows: f.write(json.dumps(r,ensure_ascii=False)+"\n")
    with open(SPEND,"a") as f:
        for r in rows:
            usd=(r["tin"]*PRICE[0]+r["tout"]*PRICE[1])/1e6*BATCH_FACTOR; f.write(json.dumps({"wid":r["wid"],"job":k,"in_tok":r["tin"],"out_tok":r["tout"],"usd":round(usd,6),"inr":round(usd*USD_INR,4),"inr_if_standard_price":round(usd/BATCH_FACTOR*USD_INR,4),"basis":"UNVERIFIED batch=50% of standard list price"})+"\n")
    J[k]["collected"]=True; json.dump(J,open(JOBS,"w")); print("collected",len(rows),"ok",sum(r["ok"] for r in rows))
