# jury common lib (jury-20261205). Never prints credentials.
import os,sys,json,re,time,subprocess,threading,base64,hashlib
W=os.path.expanduser("~/oc/fable/jury-20261205")
USD_INR=85.0
GC=os.path.expanduser("~/google-cloud-sdk/bin/gcloud")
ENV=dict(os.environ,CLOUDSDK_ACTIVE_CONFIG_NAME="evenprod",PYTHONDONTWRITEBYTECODE="1")
PROJECT="clinical-infra"
_lock=threading.Lock()
# ---- spend (INR). prices UNVERIFIED list prices, online (non-batch) = full price
PRICE_USD={"gemini-4-hydrogen":(1.5,7.5),"gemini-4-neon":(3.0,15.0),"gemini-4-carbon":(4.0,20.0),
 "voxtral":(0.15,0.6),"sonnet":(3.0,15.0),"sarvam-105b":(1.0,4.0)}
SARVAM_STT_INR_PER_HOUR=30.0; SARVAM_TRANSLATE_INR_PER_1K_CHARS=0.2; SARVAM_TRANSLIT_INR_PER_1K_CHARS=0.05
def log_spend(kind,model,inr,**kw):
    with _lock:
        with open(W+"/spend.jsonl","a") as f:
            f.write(json.dumps(dict(ts=time.strftime("%FT%T"),kind=kind,model=model,inr=round(inr,4),basis="UNVERIFIED list price",**kw))+"\n")
def spent_inr():
    t=0.0
    try:
        for l in open(W+"/spend.jsonl"): t+=json.loads(l).get("inr",0)
    except FileNotFoundError: pass
    return t
def tok_cost(model,tin,tout):
    p=PRICE_USD[model]; return (tin*p[0]+tout*p[1])/1e6*USD_INR
# ---- vertex
_tok={"t":0,"v":None}
def vtoken():
    with _lock:
        if time.time()-_tok["t"]>1500:
            _tok["v"]=subprocess.check_output([GC,"auth","print-access-token"],env=ENV,text=True,timeout=90).strip(); _tok["t"]=time.time()
        return _tok["v"]
import requests
def gemini(model,mp3,prompt,max_out=6000,retries=4):
    body={"contents":[{"role":"user","parts":[{"inlineData":{"mimeType":"audio/mp3","data":base64.b64encode(mp3).decode()}},{"text":prompt}]}],
          "generationConfig":{"temperature":0,"maxOutputTokens":max_out}}
    url=f"https://aiplatform.googleapis.com/v1/projects/{PROJECT}/locations/global/publishers/google/models/{model}:generateContent"
    last=None
    for a in range(retries):
        try:
            r=requests.post(url,headers={"Authorization":"Bearer "+vtoken()},json=body,timeout=120)
            if r.status_code==401: _tok["t"]=0; last="http 401"; time.sleep(2); continue
            if r.status_code in (429,500,502,503,504): last=f"http {r.status_code}"; time.sleep(3*2**a); continue
            if r.status_code>=400: raise RuntimeError(f"http {r.status_code} {r.text[:200]}")
            j=r.json(); u=j.get("usageMetadata",{}); c=(j.get("candidates") or [{}])[0]
            text="".join(p.get("text","") for p in (c.get("content") or {}).get("parts",[]) if not p.get("thought"))
            tin=u.get("promptTokenCount",0); tout=u.get("candidatesTokenCount",0)+u.get("thoughtsTokenCount",0)
            return text,tin,tout
        except requests.RequestException as e: last=repr(e)[:150]; time.sleep(3*2**a)
    raise RuntimeError("gemini failed "+str(last))
# ---- bedrock (profile bedrock, region ap-south-1)
_br=None
def bedrock():
    global _br
    with _lock:
        if _br is None:
            import boto3
            os.environ["AWS_PROFILE"]="bedrock"
            _br=boto3.Session(profile_name="bedrock",region_name="ap-south-1").client("bedrock-runtime")
        return _br
def converse(model_id,content,max_tokens=800,system=None,retries=3):
    last=None
    for a in range(retries):
        try:
            kw=dict(modelId=model_id,messages=[{"role":"user","content":content}],inferenceConfig=({"maxTokens":max_tokens} if "anthropic" in model_id else {"maxTokens":max_tokens,"temperature":0}))
            if system: kw["system"]=[{"text":system}]
            o=bedrock().converse(**kw)
            text="".join(b.get("text","") for b in o["output"]["message"]["content"])
            u=o.get("usage",{}); return text,u.get("inputTokens",0),u.get("outputTokens",0)
        except Exception as e:
            last=repr(e)[:200]; time.sleep(3*2**a)
    raise RuntimeError("bedrock failed "+str(last))
# ---- sarvam gateway
_gw=None
def gateway():
    global _gw
    with _lock:
        if _gw is None:
            sys.path.insert(0,os.path.expanduser("~/dev/eta-lab-run/kit"))
            from reb import sarvam_lane as sl
            _gw=sl.Gateway()
        return _gw
def jparse(text):
    t=text.strip(); t=re.sub(r"^```(?:json)?","",t).strip(); t=re.sub(r"```$","",t).strip()
    for o,c in (("{","}"),("[","]")):
        i=t.find(o); j=t.rfind(c)
        if i>=0 and j>i:
            try: return json.loads(t[i:j+1])
            except Exception: pass
    raise ValueError("no json")
def clip_mp3(src,t0,dur,dst=None):
    """cut [t0,t0+dur) from src -> mp3 16k mono 32k bytes"""
    cmd=["ffmpeg","-v","error","-ss",f"{max(0,t0):.2f}","-t",f"{dur:.2f}","-i",src,"-ac","1","-ar","16000","-codec:a","libmp3lame","-b:a","32k","-f","mp3","-"]
    b=subprocess.run(cmd,capture_output=True,timeout=120).stdout
    if dst: open(dst,"wb").write(b)
    return b
# ---- translit (romanize) with disk cache
import unicodedata
_tc={}; _tcl=threading.Lock()
def _load_tc():
    p=W+"/translit_cache.jsonl"
    if os.path.exists(p):
        for l in open(p):
            try: o=json.loads(l); _tc[o["k"]]=o["v"]
            except Exception: pass
_load_tc()
def is_latin_text(s):
    return not re.search(r"[ऀ-෿]",s)
def translit(text):
    k=hashlib.sha1(text.encode()).hexdigest()
    if k in _tc: return _tc[k]
    r=gateway().call("POST","/transliterate",{"input":text,"source_language_code":"auto","target_language_code":"en-IN"})
    v=r.get("transliterated_text","")
    log_spend("sarvam_translit","transliterate",len(text)/1000*SARVAM_TRANSLIT_INR_PER_1K_CHARS,chars=len(text))
    with _tcl:
        _tc[k]=v
        open(W+"/translit_cache.jsonl","a").write(json.dumps({"k":k,"v":v},ensure_ascii=False)+"\n")
    return v
def translit_segments(texts,maxc=800):
    """texts: list of str -> list of romanized str (Latin passes through)"""
    out=[None]*len(texts); idx=[i for i,t in enumerate(texts) if not is_latin_text(t)]
    for i,t in enumerate(texts):
        if is_latin_text(t): out[i]=t
    g=[];cur=[];n=0
    for i in idx:
        if cur and n+len(texts[i])>maxc: g.append(cur);cur=[];n=0
        cur.append(i);n+=len(texts[i])+1
    if cur: g.append(cur)
    for grp in g:
        try:
            r=[x.strip() for x in translit(" ### ".join(texts[i] for i in grp)).split("###")]
        except Exception: r=[]
        if len(r)==len(grp):
            for i,v in zip(grp,r): out[i]=v
        else:
            for i in grp:
                try: out[i]=translit(texts[i])
                except Exception: out[i]=""
    return out
def sarvam_chat(payload,timeout=300,tries=2):
    gw=gateway(); sys.path.insert(0,os.path.expanduser("~/dev/eta-lab-run/kit"))
    from reb import sarvam_lane as sl
    body=json.dumps(payload).encode(); url=sl.BASE+"/v1/chat/completions"; last=None
    for a in range(tries):
        h=sl.sigv4_headers("POST",url,body,gw.creds()); h["content-type"]="application/json"
        try:
            r=requests.post(url,data=body,headers=h,timeout=timeout)
            if r.status_code==429 or r.status_code>=500: last=f"http {r.status_code}"; time.sleep(5*(a+1)); continue
            if r.status_code>=400: raise RuntimeError(f"http {r.status_code}")
            return r.json()
        except requests.RequestException as e: last=repr(e)[:100]; time.sleep(3)
    raise RuntimeError("sarvam chat failed "+str(last))
