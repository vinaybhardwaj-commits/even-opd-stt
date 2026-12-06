import os,sys,json,time,base64,subprocess,threading,urllib.request,urllib.error,re
sys.dont_write_bytecode=True
W=os.path.expanduser('~/oc/fable/gemini-audit-20261206')
GC=os.path.expanduser('~/google-cloud-sdk/bin/gcloud')
ENV=dict(os.environ,CLOUDSDK_ACTIVE_CONFIG_NAME='etasa',GOOGLE_APPLICATION_CREDENTIALS=os.path.expanduser('~/.config/eta-gcp/clinical-infra-sa.json'),GOOGLE_CLOUD_PROJECT='clinical-infra',PYTHONDONTWRITEBYTECODE='1')
MODELS={'neon':'gemini-4-neon','carbon':'gemini-4-carbon'}
PRICE={'gemini-4-neon':(3.0,15.0),'gemini-4-carbon':(4.0,20.0)}
lk=threading.Lock(); _t={'t':None,'at':0}
def token():
    with lk:
        if _t['t'] is None or time.time()-_t['at']>2400:
            _t['t']=subprocess.check_output([GC,'auth','print-access-token'],env=ENV,text=True,timeout=90).strip(); _t['at']=time.time()
        return _t['t']
def status(msg):
    with lk, open(W+'/status.log','a') as f: f.write(time.strftime('%F %T ')+msg+'\n')
def call(model,parts,maxout=32768,tag=''):
    url=f'https://aiplatform.googleapis.com/v1/projects/clinical-infra/locations/global/publishers/google/models/{model}:generateContent'
    body={'contents':[{'role':'user','parts':parts}],'generationConfig':{'temperature':0,'maxOutputTokens':maxout}}
    last=None
    for k in range(6):
        try:
            req=urllib.request.Request(url,data=json.dumps(body).encode(),headers={'Authorization':'Bearer '+token(),'Content-Type':'application/json'})
            r=json.load(urllib.request.urlopen(req,timeout=600))
            c=(r.get('candidates') or [{}])[0]
            text=''.join(p.get('text','') for p in (c.get('content') or {}).get('parts',[]) if not p.get('thought'))
            u=r.get('usageMetadata',{}); tin=u.get('promptTokenCount',0); tout=u.get('candidatesTokenCount',0)+u.get('thoughtsTokenCount',0)
            p=PRICE[model]; usd=(tin*p[0]+tout*p[1])/1e6
            with lk, open(W+'/spend.jsonl','a') as f: f.write(json.dumps(dict(ts=time.time(),model=model,tag=tag,tin=tin,tout=tout,usd=usd))+'\n')
            return text
        except urllib.error.HTTPError as e:
            last='HTTP %s %s'%(e.code,e.read().decode()[:200])
            if e.code not in (429,500,503,504): break
        except Exception as e: last=repr(e)
        time.sleep(5*(k+1))
    raise RuntimeError(last)
