import os,sys,json,re,time,subprocess,urllib.request,urllib.error
HO=os.path.expanduser('~/oc/fable/heldout-labels-20261205')
OUT=os.path.expanduser('~/oc/fable/sttft-v3-20261205/labeler')
sys.path.insert(0,HO+'/pylib')
PROJECT='clinical-infra'; BUCKET='gs://clinical-infra-eta-labels'
GC=os.path.expanduser('~/google-cloud-sdk/bin/gcloud')
ENV=dict(os.environ,CLOUDSDK_ACTIVE_CONFIG_NAME='etasa',GOOGLE_APPLICATION_CREDENTIALS=os.path.expanduser('~/.config/eta-gcp/clinical-infra-sa.json'),GOOGLE_CLOUD_PROJECT='clinical-infra',PYTHONDONTWRITEBYTECODE='1')
USD_INR=85.0; CAP_INR=45000.0; SAFETY_INR=400.0      # v0.2 hard cap for ALL labelling of the newly added consults (D4 gate)
MODELS={'h':'gemini-4-hydrogen','n':'gemini-4-neon','c':'gemini-4-carbon'}
# Vertex STANDARD list prices (USD/M tokens in,out) carried over from the bake-off code; batch assumed 50% of standard (UNVERIFIED unless REPORT says otherwise)
PRICE={'gemini-4-hydrogen':(1.5,7.5),'gemini-4-neon':(3.0,15.0),'gemini-4-carbon':(4.0,20.0)}
BATCH_FACTOR=0.5
SPEND=OUT+'/spend.jsonl'
PROMPT=open(OUT+'/prompt.txt').read()
def norm(s): return re.sub(r'\s+',' ',re.sub(r'[^a-z0-9 +]',' ',(s or '').lower())).strip()
def gc(args,timeout=280):
    return subprocess.run([GC]+args+['--project='+PROJECT],env=ENV,capture_output=True,text=True,timeout=timeout)
def token():
    return subprocess.check_output([GC,'auth','print-access-token'],env=ENV,text=True,timeout=90).strip()
def spent_inr():
    t=0.0
    try:
        for l in open(SPEND): t+=json.loads(l).get('inr',0)
    except FileNotFoundError: pass
    return t
def cost_usd(model,tin,tout):
    p=PRICE[model]; return (tin*p[0]+tout*p[1])/1e6*BATCH_FACTOR
def parse(text,terms):
    t=text.strip(); t=re.sub(r'^```(?:json)?','',t).strip(); t=re.sub(r'```$','',t).strip()
    i=t.find('['); j=t.rfind(']')
    if i<0 or j<i: raise ValueError('no json array')
    arr=json.loads(t[i:j+1])
    if not isinstance(arr,list) or not all(isinstance(x,dict) for x in arr): raise ValueError('bad shape')
    byn={norm(x):x for x in terms}; out={}
    for k,o in enumerate(arr):
        key=byn.get(norm(str(o.get('term',''))))
        if key is None and len(arr)==len(terms): key=terms[k]
        if key is None or key in out: continue
        sp=str(o.get('spoken','')).strip().lower()
        if sp not in ('yes','no','unsure'): sp=None
        ts=o.get('t_sec')
        try: ts=float(ts) if ts is not None else None
        except Exception: ts=None
        out[key]=dict(spoken=sp,t_sec=ts,heard_as=str(o.get('heard_as') or '')[:200])
    return out
def c2o(tmap,c):
    for cs,ce,os_ in tmap:
        if cs<=c<=ce: return os_+(c-cs)
    return None
