"""Vertex BATCH (project clinical-infra, location global, model gemini-4-neon, bucket gs://clinical-infra-eta-labels/v2/). usage: neon_batch.py upload|mk|submit|poll|collect"""
import os,sys,json,re,time,random,subprocess,urllib.request,urllib.error,glob
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from common import W
PROJECT="clinical-infra"; BUCKET="gs://clinical-infra-eta-labels/v02neon"; MODEL="gemini-4-neon"; LOC="global"
GC=os.path.expanduser("~/google-cloud-sdk/bin/gcloud"); ENV=dict(os.environ,CLOUDSDK_ACTIVE_CONFIG_NAME="etasa",PYTHONDONTWRITEBYTECODE="1")
USD_INR=85.0; PRICE=(3.0,15.0); BATCH_FACTOR=0.5; CAP_INR=float(open(W+"state/cap_inr").read()) if os.path.exists(W+"state/cap_inr") else 25000.0   # total INR cap for labeller + Neon (override: write the number into state/cap_inr)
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
    todo=[l.strip() for l in open(W+"data/neon_todo.txt") if l.strip()]; rc=0
    for i in range(0,len(todo),200):
        r=gc(["storage","cp"]+[W+"data/win_audio/%s.mp3"%x for x in todo[i:i+200]]+[BUCKET+"/audio/"]); rc|=r.returncode; print("upload",i,"rc",r.returncode,r.stderr[-200:])
    print("upload rc",rc); sys.exit(rc)
elif cmd=="mk":
    P=open(W+"scripts/neon_prompt.txt").read(); rng=random.Random(7); n_tok=0
    done=set()
    if os.path.exists(RAW):
        for l in open(RAW):
            o=json.loads(l)
            if o["ok"]: done.add(o["wid"])
    todo=[w for w in ws if w["wid"] not in done]
    tin_=[];tout_=[]
    for l in open(W+"data/neon_spend_v2.jsonl"):
        o=json.loads(l); tin_.append(o["in_tok"]); tout_.append(o["out_tok"])
    per=((sum(tin_)/len(tin_))*PRICE[0]+(sum(tout_)/len(tout_))*PRICE[1])/1e6*BATCH_FACTOR*USD_INR*1.3      # INR per window, v0.1 measured mean tokens, 1.3x margin
    spent=sum(json.loads(l).get("inr",0) for l in open(SPEND)) if os.path.exists(SPEND) else 0.0
    other=0.0                                                         # labeller spend already booked in spend.jsonl (what label_gemini) counts against the same INR 25000 cap
    if os.path.exists(W+"spend.jsonl"):
        for l in open(W+"spend.jsonl"):
            o=json.loads(l)
            if o.get("what","").startswith("label_gemini"): other+=o.get("inr",0)
    room=CAP_INR-300-spent-other; fit=int(max(0,room)//per)
    print("windows without Neon text",len(todo),"per-window est INR %.2f, room INR %.0f -> fit %d (neon spent %.0f, labeller %.0f, cap %.0f)"%(per,room,fit,spent,other,CAP_INR))
    if fit<len(todo):          # budget-aware: send the highest-value windows first (label/jury/verdict events before bare clinical-token windows); the rest keep the Saaras text
        import hashlib
        def tier(w):
            if set(w["kinds"])&{"neon_yes","jury_yes","verdict"}: return 0            # a label / jury / verdict event: the clinical word is known to be spoken here
            hw={x for t in H[w["uid"]]["terms"] for x in re.findall(r"[a-z]{4,}",t.lower())}
            return 1 if {t.lower() for t in (w.get("event_terms") or [])}&hw else 2     # lexicon hit that is also one of this consult's own prescription/test/dx words, then the rest
        todo.sort(key=lambda w:(tier(w),-len(set(w.get("event_terms") or [])),hashlib.md5(w["wid"].encode()).hexdigest()))
        tc={}
        for w in todo[:fit]: tc[tier(w)]=tc.get(tier(w),0)+1
        print("TRUNCATED to budget: sending %d of %d windows; tiers sent %s"%(fit,len(todo),tc)); todo=todo[:fit]
    est=len(todo)*per
    if not todo: print("CAP GUARD: no budget left"); sys.exit(75)
    open(W+"data/neon_todo.txt","w").write("\n".join(w["wid"] for w in todo))
    p=W+"data/neon_in.jsonl"
    with open(p,"w") as f:
        for w in todo:
            h=H[w["uid"]]; terms=list(h["terms"])+list(h["canaries"]); rng.shuffle(terms)
            prompt=P.replace("{{TERMS}}",json.dumps(terms,ensure_ascii=False,indent=0))
            f.write(json.dumps({"request":{"contents":[{"role":"user","parts":[{"fileData":{"mimeType":"audio/mp3","fileUri":"%s/audio/%s.mp3"%(BUCKET,w["wid"])}},{"text":prompt}]}],"generationConfig":{"temperature":0,"maxOutputTokens":32768}}})+"\n")
    if os.environ.get("NEON_DRY"): print("NEON_DRY: would send",len(todo),"windows, est INR %.0f"%est); sys.exit(0)
    a=len(jobs())+1; name="v02_%d"%a; r=gc(["storage","cp",p,"%s/runs/%s/in.jsonl"%(BUCKET,name)]); print(name,"upload rc",r.returncode)
elif cmd=="submit":
    a=len(jobs())+1; name="v02_%d"%a
    body={"displayName":"eta-v02neon-"+name,"model":"publishers/google/models/"+MODEL,"inputConfig":{"instancesFormat":"jsonl","gcsSource":{"uris":["%s/runs/%s/in.jsonl"%(BUCKET,name)]}},"outputConfig":{"predictionsFormat":"jsonl","gcsDestination":{"outputUriPrefix":"%s/runs/%s/out/"%(BUCKET,name)}}}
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
