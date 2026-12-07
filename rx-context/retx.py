"""Gemini RE-TRANSCRIPTION lane (Vertex BATCH only). usage: retx.py sel K | mk RUN [N] | submit RUN | poll RUN | collect RUN | apply RUN
RUN dirs under work/retx/RUN (canary = 50 windows, full = the rest). Spend ledger work/retx/spend.jsonl, HARD CAP INR 5000 (RX_RETX_CAP) for this step, batch price.
Merge rule (apply): replace label only if new transcript has a hinted term the old text lacks AND char similarity >=0.6 outside the term span; else keep old and log why."""
import os,sys,json,re,time,random,subprocess,urllib.request,urllib.error
sys.dont_write_bytecode=True
H=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,H); R=H+"/retx/"; os.makedirs(R,exist_ok=True)
import cands
cmd=sys.argv[1]
PROJECT="clinical-infra"; LOC="global"; MODEL=os.environ.get("RX_MODEL","gemini-4-neon"); PRICE={"gemini-4-neon":(3.0,15.0),"gemini-4-hydrogen":(1.5,7.5)}[MODEL]
USD_INR=85.0; BATCH=0.5; CAP=float(os.environ.get("RX_RETX_CAP","5000")); SPEND=R+"spend.jsonl"
THINK=os.environ.get("RX_THINK","low")  # thinkingLevel: gemini-4-neon REJECTS thinkingBudget (HTTP 400 "Thinking budget is not supported... use thinking level"); "minimal" also rejected; "low" accepted and cuts thought tokens ~19x (online test). "none" = omit the field
GC=os.path.expanduser("~/google-cloud-sdk/bin/gcloud"); ENV=dict(os.environ,CLOUDSDK_ACTIVE_CONFIG_NAME="etasa",PYTHONDONTWRITEBYTECODE="1")
def gc(a,timeout=900): return subprocess.run([GC]+a+["--project="+PROJECT],env=ENV,capture_output=True,text=True,timeout=timeout)
def token(): return subprocess.check_output([GC,"auth","print-access-token"],env=ENV,text=True,timeout=90).strip()
def api(m,url,body=None):
    req=urllib.request.Request(url,method=m,data=json.dumps(body).encode() if body is not None else None,headers={"Authorization":"Bearer "+token(),"Content-Type":"application/json"})
    try: return json.load(urllib.request.urlopen(req,timeout=120))
    except urllib.error.HTTPError as e: raise SystemExit("HTTP %s %s"%(e.code,e.read().decode()[:600]))
BASE="https://aiplatform.googleapis.com"
PROMPT='''You are transcribing a short clip from a doctor-patient consultation at a hospital in India. The speech is Kannada, Hindi or Telugu, often mixed with English inside one sentence.

Write a verbatim transcript of everything said in the clip, in the script the speakers use: Kannada in Kannada script, Hindi in Devanagari, Telugu in Telugu script. Do not translate. Keep the words in the order spoken. Do not summarise and do not correct grammar.
Clinical words (drug names, brand or generic; tests; diagnoses; procedures; other English medical words) must be written exactly as spoken, in English, using Latin letters, inside the Indic sentence. Example: "ಇವತ್ತು Pantoprazole ತಗೊಳ್ಳಿ". All other words stay in the native script. Numbers may be written as digits. If the whole clip is English, write it in English.

Spelling hints. These terms may or may not be spoken in this clip. They come from the doctor's written prescription, not from this audio. Use them ONLY to spell a word you actually hear. Never add a term because it is on the list, and do not repair or complete the speech from the list.
{{TERMS}}

Also list which of the hint terms you actually heard, as spoken, with seconds from the start of the clip.
If the clip holds no speech, return an empty text.
Return ONLY a JSON object, no markdown fences: {"text": "<the transcript>", "terms": [{"term": "<hint term as listed>", "t": <seconds>}]}'''
def nz(x): return re.sub(r"[^a-z0-9]","",x.lower())
def spent(): return sum(json.loads(l).get("inr",0) for l in open(SPEND)) if os.path.exists(SPEND) else 0.0
if cmd=="sel":
    import numpy as np, feat
    K=int(sys.argv[2]); rows=[json.loads(l) for l in open(H+"/all_match.jsonl")]; rows=[r for r in rows if r['rx']['status']=='need_audio']
    C=cands.load({r['uid'] for r in rows}); X=np.array(feat.feats(rows,C)); o=np.argsort(-X[:,0])[:K]
    sys.path.insert(0,'/home/eta/oc/fable/termmetrics-v2-20261206')
    from tm2 import ph,roman; from rapidfuzz import process,fuzz
    def key(tk): return "".join(ph(roman(t.lower())) for t in tk)
    out=open(R+"windows.jsonl","w"); nh=0
    for i in o:
        r=rows[i]; w=[re.sub(r"[^\w]","",x) for x in r['text'].split()]; nzt=" ".join(nz(x) for x in w)
        sc=[]
        for t in C[r['uid']]:
            if nz(t) in nzt.replace(" ",""): continue                 # term already literal in the text: drop from hints
            n=len(t.split()); tk=key(t.split()); b=0
            for j in range(len(w)-n+1):
                k=key(w[j:j+n])
                if len(k)>=3: b=max(b,fuzz.ratio(k,tk))
            sc.append((b,t))
        sc.sort(reverse=True); hints=[t for b,t in sc[:8]]
        if not hints: continue
        r['retx']={'nearmiss':round(float(X[i,0]),3),'hints':hints}; out.write(json.dumps(r,ensure_ascii=False)+"\n"); nh+=1
    print("selected",nh,"of top",K,"-> work/retx/windows.jsonl")
    sys.exit(0)
if cmd=="mk":
    RUN=sys.argv[2]; N=int(sys.argv[3]) if len(sys.argv)>3 else None; D=R+RUN; os.makedirs(D+"/audio",exist_ok=True); BUCKET="gs://clinical-infra-eta-labels/v05retx/"+RUN
    import subprocess as sp
    rows=[json.loads(l) for l in open(R+"windows.jsonl")]
    done=set()
    for fn in os.listdir(R):
        if fn.endswith("_raw.jsonl"):
            for l in open(R+fn):
                o=json.loads(l)
                if o["ok"]: done.add(o["id"])
    rows=[r for r in rows if r['id'].replace('+','_') not in done]
    if N:
        random.Random(9).shuffle(rows); rows=rows[:N]
    # per-window INR: measured canary rate x1.15 if a canary has been collected, else the v0.2 Neon re-transcription rate (INR 3.19/window incl. thinking tokens, sttft-v3 neon_spend_v2.jsonl), UNVERIFIED for this prompt
    per=3.2
    if os.path.exists(R+"canary_rate.json"): per=json.load(open(R+"canary_rate.json"))["inr_per_window"]*1.15
    room=CAP-spent(); fit=int(max(0,room)//per); print("per-window est INR %.2f, room INR %.0f -> fit %d of %d"%(per,room,fit,len(rows)))
    rows=rows[:fit]
    if os.environ.get("RX_DRY") or not rows: sys.exit(0)
    def cut(r,out):
        ins=[]
        for p in r["parts"]: ins+=["-i",p["path"]]
        n=len(r["parts"]); f=("".join("[%d:a]"%i for i in range(n))+"concat=n=%d:v=0:a=1[o]"%n) if n>1 else "[0:a]anull[o]"
        return subprocess.run(["ffmpeg","-y","-loglevel","error"]+ins+["-filter_complex",f,"-map","[o]","-ar","16000","-ac","1","-b:a","32k",out]).returncode==0
    ok=[]
    for i in range(0,len(rows),200):
        ch=[]
        for r in rows[i:i+200]:
            fn=D+"/audio/%s.mp3"%r["id"].replace("+","_")
            if cut(r,fn): ch.append((r,fn))
        if ch:
            u=gc(["storage","cp"]+[c[1] for c in ch]+[BUCKET+"/audio/"]); print("upload",i,u.returncode,u.stderr[-150:])
            if u.returncode==0: ok+=ch
        for c in ch: os.path.exists(c[1]) and os.remove(c[1])
    gen={"temperature":0,"maxOutputTokens":8192}
    if THINK!="none": gen["thinkingConfig"]={"thinkingLevel":THINK}
    with open(D+"/in.jsonl","w") as f, open(D+"/meta.jsonl","w") as g:
        for r,fn in ok:
            i=r["id"].replace("+","_")
            f.write(json.dumps({"request":{"contents":[{"role":"user","parts":[{"fileData":{"mimeType":"audio/mp3","fileUri":"%s/audio/%s.mp3"%(BUCKET,i)}},{"text":PROMPT.replace("{{TERMS}}",json.dumps(r["retx"]["hints"],ensure_ascii=False))}]}],"generationConfig":gen}})+"\n")
            g.write(json.dumps({"id":r["id"],"old":r["text"],"hints":r["retx"]["hints"],"lang":r["lang"],"dur":r["dur"]},ensure_ascii=False)+"\n")
    r=gc(["storage","cp",D+"/in.jsonl",BUCKET+"/in.jsonl"]); print("mk done",len(ok),"rc",r.returncode)
elif cmd in("submit","poll","collect"):
    RUN=sys.argv[2]; D=R+RUN; BUCKET="gs://clinical-infra-eta-labels/v05retx/"+RUN; JOBS=D+"/jobs.json"
    if cmd=="submit":
        if spent()>=CAP: raise SystemExit("CAP reached INR %.0f"%spent())
        body={"displayName":"eta-v05retx-"+RUN,"model":"publishers/google/models/"+MODEL,"inputConfig":{"instancesFormat":"jsonl","gcsSource":{"uris":[BUCKET+"/in.jsonl"]}},"outputConfig":{"predictionsFormat":"jsonl","gcsDestination":{"outputUriPrefix":BUCKET+"/out/"}}}
        r=api("POST","%s/v1/projects/%s/locations/%s/batchPredictionJobs"%(BASE,PROJECT,LOC),body); json.dump({"name":r["name"],"submitted":time.strftime("%FT%T")},open(JOBS,"w")); print("submitted",r.get("state"))
    elif cmd=="poll":
        r=api("GET","%s/v1/%s"%(BASE,json.load(open(JOBS))["name"])); print(r.get("state"),r.get("completionStats"),r.get("error"))
    else:
        ls=gc(["storage","ls","-r",BUCKET+"/out/"]); rows=[]
        for fn in [x for x in ls.stdout.split() if x.endswith(".jsonl")]:
            for l in gc(["storage","cat",fn],timeout=900).stdout.splitlines():
                if not l.strip(): continue
                o=json.loads(l)
                try: uri=o["request"]["contents"][0]["parts"][0]["fileData"]["fileUri"]
                except Exception: continue
                wid=uri.rsplit("/",1)[1][:-4]; rec={"id":wid,"ok":False,"text":None,"terms":[],"tin":0,"tout":0,"err":""}
                resp=o.get("response") or {}; u=resp.get("usageMetadata",{}); rec["tin"]=u.get("promptTokenCount",0); rec["tout"]=u.get("candidatesTokenCount",0)+u.get("thoughtsTokenCount",0)
                if o.get("status"): rec["err"]="status:"+str(o["status"])[:200]
                else:
                    c=(resp.get("candidates") or [{}])[0]; text="".join(p.get("text","") for p in (c.get("content") or {}).get("parts",[]) if not p.get("thought"))
                    t=re.sub(r"^```(?:json)?","",text.strip()).strip(); t=re.sub(r"```$","",t).strip()
                    try: j=json.loads(t[t.find("{"):t.rfind("}")+1]); rec["text"]=str(j.get("text","")).strip(); rec["terms"]=j.get("terms") or []; rec["ok"]=True
                    except Exception as e: rec["err"]="bad_json "+repr(e)[:100]
                rows.append(rec)
        with open(R+RUN+"_raw.jsonl","a") as f:
            for r in rows: f.write(json.dumps(r,ensure_ascii=False)+"\n")
        tot=0
        with open(SPEND,"a") as f:
            for r in rows: usd=(r["tin"]*PRICE[0]+r["tout"]*PRICE[1])/1e6*BATCH; tot+=usd*USD_INR; f.write(json.dumps({"run":RUN,"id":r["id"],"inr":round(usd*USD_INR,4),"tin":r["tin"],"tout":r["tout"],"basis":"UNVERIFIED batch=50% list"})+"\n")
        n=max(1,len(rows)); json.dump({"inr_per_window":tot/n,"n":len(rows),"run":RUN,"mean_tout":sum(r["tout"] for r in rows)/n},open(R+"canary_rate.json" if RUN=="canary" else D+"/rate.json","w"))
        print("collected",len(rows),"ok",sum(r["ok"] for r in rows),"INR %.1f (%.2f/window); total retx spend INR %.1f of cap %.0f"%(tot,tot/n,spent(),CAP))
elif cmd=="online":      # launch gate: N real requests through the same builder output (D/in.jsonl) via generateContent
    RUN=sys.argv[2]; N=int(sys.argv[3]) if len(sys.argv)>3 else 3; D=R+RUN
    U="%s/v1/projects/%s/locations/%s/publishers/google/models/%s:generateContent"%(BASE,PROJECT,LOC,MODEL); out=[]
    meta=[json.loads(l) for l in open(D+"/meta.jsonl")]
    for k,l in enumerate(open(D+"/in.jsonl")):
        if k>=N: break
        req=json.loads(l)["request"]; r=urllib.request.Request(U,data=json.dumps(req).encode(),headers={"Authorization":"Bearer "+token(),"Content-Type":"application/json"})
        try: o=json.load(urllib.request.urlopen(r,timeout=300))
        except urllib.error.HTTPError as e: out.append({"id":meta[k]["id"],"ok":False,"err":"HTTP %s %s"%(e.code,e.read().decode()[:300])}); continue
        u=o.get("usageMetadata",{}); c=(o.get("candidates") or [{}])[0]; text="".join(p.get("text","") for p in (c.get("content") or {}).get("parts",[]) if not p.get("thought"))
        t=re.sub(r"^```(?:json)?","",text.strip()).strip(); t=re.sub(r"```$","",t).strip(); rec={"id":meta[k]["id"],"ok":False,"hints":meta[k]["hints"],"old":meta[k]["old"]}
        try: j=json.loads(t[t.find("{"):t.rfind("}")+1]); rec.update(ok=True,text=j.get("text"),terms=j.get("terms"))
        except Exception as e: rec["err"]="bad_json "+repr(e)[:80]; rec["raw"]=text[:200]
        rec.update(tin=u.get("promptTokenCount",0),tout=u.get("candidatesTokenCount",0)+u.get("thoughtsTokenCount",0)); out.append(rec)
    inr=sum((x.get("tin",0)*PRICE[0]+x.get("tout",0)*PRICE[1])/1e6*USD_INR for x in out)   # online = full list price, upper bound
    open(SPEND,"a").write("".join(json.dumps({"run":RUN+"_online","id":x["id"],"inr":round((x.get("tin",0)*PRICE[0]+x.get("tout",0)*PRICE[1])/1e6*USD_INR,4),"basis":"online list price"})+"\n" for x in out))
    json.dump(out,open(R+"online_canary_%s.json"%RUN,"w"),ensure_ascii=False,indent=1)
    print("online",len(out),"ok",sum(x["ok"] for x in out),"mean tin %.0f tout %.0f"%(sum(x.get("tin",0) for x in out)/len(out),sum(x.get("tout",0) for x in out)/len(out)),"INR %.2f at list price (batch ~half)"%inr,"| hint terms heard:",[len(x.get("terms") or []) for x in out])
elif cmd=="apply":
    from rapidfuzz import fuzz
    RUN=sys.argv[2]; D=R+RUN; meta={}
    for l in open(D+"/meta.jsonl"): m=json.loads(l); meta[m["id"].replace("+","_")]=m
    patch=open(D+"/patch.jsonl","w"); log=open(D+"/merge_log.jsonl","w"); ex=[]; st={}
    def cnt(k): st[k]=st.get(k,0)+1
    for l in open(R+RUN+"_raw.jsonl"):
        o=json.loads(l); m=meta.get(o["id"]); 
        if not m: continue
        if not o["ok"] or not o["text"]: cnt("keep_bad_or_empty"); log.write(json.dumps({"id":m["id"],"keep":"bad_or_empty"})+"\n"); continue
        old,new=m["old"],o["text"]; hint=set(m["hints"])
        heard=[x for x in o["terms"] if isinstance(x,dict) and x.get("term") in hint]
        gained=[x for x in heard if nz(x["term"]) in nz(new) and nz(x["term"]) not in nz(old)]   # hinted term in new transcript, absent from old
        if not gained: cnt("keep_no_new_term"); log.write(json.dumps({"id":m["id"],"keep":"no_new_term"})+"\n"); continue
        stripped=new
        for x in gained: stripped=re.sub(re.escape(x["term"]),"",stripped,flags=re.I)
        sim=fuzz.ratio(re.sub(r"\s+"," ",stripped.lower()).strip(),re.sub(r"\s+"," ",old.lower()).strip())/100
        ratio=len(new)/max(1,len(old))
        if sim<0.6 or not (0.6<=ratio<=1.6): cnt("keep_disagree"); log.write(json.dumps({"id":m["id"],"keep":"disagree","sim":round(sim,3),"len_ratio":round(ratio,2),"terms":[x["term"] for x in gained]})+"\n"); continue
        cnt("merged"); patch.write(json.dumps({"id":m["id"],"text":new,"text_orig":old,"terms":[{"term":x["term"],"t":x.get("t")} for x in gained],"sim":round(sim,3),"src":"retx_"+MODEL},ensure_ascii=False)+"\n")
        ex.append({"id":m["id"],"lang":m["lang"],"terms":[x["term"] for x in gained],"before":old,"after":new,"sim":round(sim,3)})
    json.dump(ex[:10],open(D+"/examples10.json","w"),ensure_ascii=False,indent=1); st["windows"]=sum(st.values()); json.dump(st,open(D+"/apply_stats.json","w")); print(st)
