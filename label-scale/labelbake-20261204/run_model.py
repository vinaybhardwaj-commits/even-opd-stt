import os,sys,json,time,threading,base64,re,subprocess,urllib.request,urllib.error
from concurrent.futures import ThreadPoolExecutor
BASE=os.path.expanduser('~/oc/fable/labelbake-20261204')
MODEL=sys.argv[1]            # voxtral | gemini
LIMIT=int(sys.argv[2]) if len(sys.argv)>2 else 0
ONLY=sys.argv[3].split(',') if len(sys.argv)>3 else None
USD_INR=85.0; CAP_INR=6000.0
GC=os.path.expanduser('~/google-cloud-sdk/bin/gcloud')
GEM='gemini-3.1-pro-preview'
GEMID=MODEL if MODEL.startswith('gemini-') else GEM
GURL=f'https://aiplatform.googleapis.com/v1/projects/even-prod/locations/global/publishers/google/models/{GEMID}:generateContent'
VOX='mistral.voxtral-small-24b-2507'
SP=BASE+'/spend.jsonl'
lk=threading.Lock()
S=json.load(open(BASE+'/sample.json'))
PROMPT=open(BASE+'/prompt.txt').read()
items=S['items']
if ONLY: items=[i for i in items if i['id'] in ONLY]
if LIMIT: items=items[:LIMIT]
def norm(s): return re.sub(r'\s+',' ',re.sub(r'[^a-z0-9 +]',' ',(s or '').lower())).strip()
# Gemini 4 list prices, Vertex standard tier, global, USD per 1M tokens (input incl. audio / output incl. reasoning).
# Source: cloud.google.com/vertex-ai/generative-ai/pricing read 2026-12-04 via WebFetch summary (page text only partly read; Argon row labelling ambiguous, assumed = Carbon).
# Carbon/Argon: 2/10 through 30 Nov 2026, 4/20 from 1 Dec 2026 (today is after, so 4/20 used).
G4PRICE={'gemini-4-carbon':(4.0,20.0),'gemini-4-argon':(4.0,20.0),'gemini-4-neon':(3.0,15.0),'gemini-4-hydrogen':(1.5,7.5)}
def cost_usd(model,secs,tin,tout):
    if model in G4PRICE: return tin*G4PRICE[model][0]/1e6+tout*G4PRICE[model][1]/1e6
    # UNVERIFIED price assumptions: voxtral small audio ~USD 0.004/audio-minute + USD 0.30/M output tokens;
    # gemini-3.1-pro-preview USD 2.00/M input, USD 12.00/M output (thinking tokens billed as output)
    if model=='voxtral': return secs/60*0.004+tout*0.30/1e6
    return tin*2.0/1e6+tout*12.0/1e6
def spent_inr():
    t=0.0
    try:
        for l in open(SP):
            try: t+=json.loads(l).get('inr',0)
            except Exception: pass
    except FileNotFoundError: pass
    return t
_tok={'t':None,'at':0}
def gtoken():
    with lk:
        if _tok['t'] is None or time.time()-_tok['at']>2400:
            env=dict(os.environ,CLOUDSDK_ACTIVE_CONFIG_NAME='evenprod')
            _tok['t']=subprocess.check_output([GC,'auth','print-access-token'],env=env,text=True,timeout=90).strip(); _tok['at']=time.time()
        return _tok['t']
_bc=None
def bclient():
    global _bc
    if _bc is None:
        import boto3
        from botocore.config import Config
        _bc=boto3.Session(profile_name='bedrock',region_name='ap-south-1').client('bedrock-runtime',config=Config(read_timeout=200,connect_timeout=20,retries={'max_attempts':1}))
    return _bc
def call_voxtral(audio,prompt):
    r=bclient().converse(modelId=VOX,messages=[{'role':'user','content':[{'audio':{'format':'mp3','source':{'bytes':audio}}},{'text':prompt}]}],inferenceConfig={'temperature':0,'maxTokens':6000})
    text=''.join(b.get('text','') for b in r['output']['message']['content'])
    u=r['usage']; return text,u.get('inputTokens',0),u.get('outputTokens',0)
def call_gemini(audio,prompt):
    body={'contents':[{'role':'user','parts':[{'inlineData':{'mimeType':'audio/mp3','data':base64.b64encode(audio).decode()}},{'text':prompt}]}],'generationConfig':{'temperature':0,'maxOutputTokens':32768}}
    req=urllib.request.Request(GURL,data=json.dumps(body).encode(),headers={'Authorization':'Bearer '+gtoken(),'Content-Type':'application/json'})
    try: r=json.load(urllib.request.urlopen(req,timeout=280))
    except urllib.error.HTTPError as e: raise RuntimeError('HTTP %s %s'%(e.code,e.read().decode()[:300]))
    c=(r.get('candidates') or [{}])[0]
    text=''.join(p.get('text','') for p in (c.get('content') or {}).get('parts',[]) if not p.get('thought'))
    u=r.get('usageMetadata',{})
    return text,u.get('promptTokenCount',0),u.get('candidatesTokenCount',0)+u.get('thoughtsTokenCount',0)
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
DONE=BASE+f'/win_{MODEL}.jsonl'
done={}
if os.path.exists(DONE):
    for l in open(DONE):
        o=json.loads(l); done[(o['item'],o['w'])]=o
os.makedirs(BASE+f'/raw_{MODEL}',exist_ok=True)
def work(task):
    it,wi=task; w=it['windows'][wi]
    if (it['id'],wi) in done: return done[(it['id'],wi)]
    terms=[t['term'] for t in it['terms']]
    prompt=PROMPT.replace('{{TERMS}}',json.dumps(terms,ensure_ascii=False,indent=0))
    audio=open(BASE+'/'+w['file'],'rb').read(); secs=w['end']-w['start']
    rec=dict(item=it['id'],w=wi,start=w['start'],attempts=[],result=None,ok=False)
    for att in (1,2):
        if spent_inr()>CAP_INR-50:
            rec['attempts'].append(dict(att=att,status='cap_stop')); break
        t0=time.time(); st='ok'; text='';tin=tout=0;res=None;err=''
        try:
            text,tin,tout=(call_voxtral if MODEL=='voxtral' else call_gemini)(audio,prompt)
            try: res=parse(text,terms)
            except Exception as e: st='bad_json'; err=repr(e)[:200]
        except Exception as e:
            st='error'; err=repr(e)[:300]
        lat=time.time()-t0
        usd=cost_usd(MODEL,secs,tin,tout)
        with lk:
            open(SP,'a').write(json.dumps(dict(ts=time.strftime('%FT%T'),model=MODEL,item=it['id'],w=wi,att=att,status=st,in_tok=tin,out_tok=tout,audio_s=secs,latency_s=round(lat,2),usd=round(usd,6),inr=round(usd*USD_INR,4),err=err))+'\n')
        open(BASE+f'/raw_{MODEL}/{it["id"]}_w{wi}_a{att}.txt','w').write(text or err)
        rec['attempts'].append(dict(att=att,status=st,latency_s=round(lat,2),err=err))
        if st=='ok': rec['result']=res; rec['ok']=True; break
        time.sleep(4)
    with lk:
        open(DONE,'a').write(json.dumps(rec)+'\n')
    print(MODEL,it['id'],wi,rec['ok'],[a['status'] for a in rec['attempts']],flush=True)
    return rec
tasks=[(it,wi) for it in items for wi in range(len(it['windows']))]
print(MODEL,'tasks',len(tasks),flush=True)
with ThreadPoolExecutor(4 if MODEL=='voxtral' else 3) as ex: recs=list(ex.map(work,tasks))
by={(r['item'],r['w']):r for r in recs}
rows=0
with open(BASE+f'/results_{MODEL}.jsonl','w') as f:
    for it in items:
        for t in it['terms']:
            lab=[];nok=0
            for wi,w in enumerate(it['windows']):
                r=by[(it['id'],wi)]
                if r['ok']:
                    nok+=1; x=r['result'].get(t['term'])
                    if x and x['spoken']: lab.append((x['spoken'],None if x['t_sec'] is None else x['t_sec']+w['start'],x['heard_as']))
            sp=None;ts=None;ha=''
            for want in ('yes','unsure','no'):
                c=[l for l in lab if l[0]==want]
                if c:
                    sp=want
                    if want!='no':
                        cc=sorted(c,key=lambda l:(l[1] is None,l[1] or 0)); ts=cc[0][1]; ha=cc[0][2]
                    break
            f.write(json.dumps(dict(model=MODEL,item=it['id'],kind=it['kind'],consult_uid=it['consult_uid'],term=t['term'],type=t['type'],role=t['role'],signed=t['signed'],aliases=t['aliases'],spoken=sp,t_sec=ts,heard_as=ha,n_windows=len(it['windows']),windows_ok=nok))+'\n'); rows+=1
print('wrote',rows,'rows; spent INR',round(spent_inr(),2),flush=True)
