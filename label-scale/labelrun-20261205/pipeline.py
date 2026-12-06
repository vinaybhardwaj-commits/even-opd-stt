# usage: pipeline.py mkreq SET STAGE | submit SET STAGE LOC | poll SET STAGE | collect SET STAGE | label SET[,SET] | pilot
# SET = pilot|full ; STAGE = h (Hydrogen, all consults) | n (Neon, escalated consults only)
import sys,os,json,time,subprocess,urllib.request,urllib.error
sys.path.insert(0,os.path.expanduser('~/oc/fable/labelrun-20261205'))
from common import *
def items_of(s): return json.load(open(f'{OUT}/items_{s}.json'))['items']
def jobs():
    try: return json.load(open(OUT+'/jobs.json'))
    except Exception: return {}
def base(loc): return 'https://aiplatform.googleapis.com' if loc=='global' else f'https://{loc}-aiplatform.googleapis.com'
def api(method,url,body=None):
    req=urllib.request.Request(url,method=method,data=json.dumps(body).encode() if body is not None else None,headers={'Authorization':'Bearer '+token(),'Content-Type':'application/json'})
    try: return json.load(urllib.request.urlopen(req,timeout=120))
    except urllib.error.HTTPError as e: raise SystemExit('HTTP %s %s'%(e.code,e.read().decode()[:600]))
def win_file(S,st): return f'{OUT}/win_{S}_{st}.jsonl'
def agg(S,st):
    """per item: dict term->{spoken,t_sec(orig),heard_as}, plus completeness"""
    its={i['id']:i for i in items_of(S)}; recs={}
    try:
        for l in open(win_file(S,st)):
            o=json.loads(l); recs[(o['item'],o['w'])]=o
    except FileNotFoundError: return None,None
    res={};comp={}
    for iid,it in its.items():
        if not it['windows']: res[iid]={};comp[iid]=False;continue
        ok=True;lab={t['term']:[] for t in it['terms']};nlab={t['term']:0 for t in it['terms']}
        for wi,w in enumerate(it['windows']):
            r=recs.get((iid,wi))
            if not r or not r['ok']: ok=False; continue
            for term,x in r['result'].items():
                if x['spoken']:
                    tc=None if x['t_sec'] is None else c2o(it['tmap'],w['cstart']+x['t_sec'])
                    lab[term].append((x['spoken'],tc,x['heard_as']))
        out={}
        for term,L in lab.items():
            sp=None;ts=None;ha=''
            for want in ('yes','unsure','no'):
                c=[l for l in L if l[0]==want]
                if c:
                    sp=want
                    if want!='no':
                        cc=sorted(c,key=lambda l:(l[1] is None,l[1] or 0)); ts=cc[0][1]; ha=cc[0][2]
                    break
            out[term]=dict(spoken=sp,t_sec=ts,heard_as=ha)
        res[iid]=out; comp[iid]=ok and all(v['spoken'] for v in out.values())
    return res,comp
def escalation(S):
    H,comp=agg(S,'h'); its=items_of(S); esc={}
    if H is None: return esc
    for it in its:
        if not it['windows']: continue
        r=set(); h=H[it['id']]
        for t in it['terms']:
            x=h.get(t['term'],{})
            if x.get('spoken')=='unsure': r.add('unsure')
            if t['role']=='decoy' and x.get('spoken')=='yes': r.add('canary_yes')
        if not comp[it['id']]: r.add('incomplete')
        if r: esc[it['id']]=sorted(r)
    return esc
def est_cost_inr(S,st,ids):
    m=MODELS[st]; its=[i for i in items_of(S) if i['id'] in ids]; tin=tout=0
    for it in its:
        for w in it['windows']: tin+=(w['cend']-w['cstart'])*26+700; tout+=1800
    return cost_usd(m,tin,tout)*USD_INR*1.5
cmd=sys.argv[1]
if cmd=='mkreq':
    S,st=sys.argv[2],sys.argv[3]
    its=items_of(S)
    if st=='n': esc=escalation(S); its=[i for i in its if i['id'] in esc]
    ids={i['id'] for i in its}; e=est_cost_inr(S,st,ids)
    print('requests for',len(its),'consults; est cost INR %.0f (incl 1.5x margin); spent %.1f'%(e,spent_inr()))
    if spent_inr()+e>CAP_INR-100: raise SystemExit('CAP would be exceeded; stop')
    p=f'{OUT}/in_{S}_{st}.jsonl'; n=0
    with open(p,'w') as f:
        for it in its:
            terms=[t['term'] for t in it['terms']]
            prompt=PROMPT.replace('{{TERMS}}',json.dumps(terms,ensure_ascii=False,indent=0))
            for w in it['windows']:
                f.write(json.dumps({'request':{'contents':[{'role':'user','parts':[{'fileData':{'mimeType':'audio/mp3','fileUri':w['uri']}},{'text':prompt}]}],'generationConfig':{'temperature':0,'maxOutputTokens':32768}}})+'\n'); n+=1
    r=gc(['storage','cp',p,f'{BUCKET}/runs/{S}_{st}/in.jsonl']); print('requests',n,'upload rc',r.returncode,r.stderr[-200:])
elif cmd=='submit':
    S,st,loc=sys.argv[2],sys.argv[3],sys.argv[4]; m=MODELS[st]
    body={'displayName':f'eta-labels-{S}-{st}','model':f'publishers/google/models/{m}','inputConfig':{'instancesFormat':'jsonl','gcsSource':{'uris':[f'{BUCKET}/runs/{S}_{st}/in.jsonl']}},'outputConfig':{'predictionsFormat':'jsonl','gcsDestination':{'outputUriPrefix':f'{BUCKET}/runs/{S}_{st}/out/'}}}
    r=api('POST',f'{base(loc)}/v1/projects/{PROJECT}/locations/{loc}/batchPredictionJobs',body)
    J=jobs(); J[f'{S}_{st}']=dict(name=r['name'],loc=loc,model=m); json.dump(J,open(OUT+'/jobs.json','w')); print('submitted',r['name'],r.get('state'))
elif cmd=='poll':
    S,st=sys.argv[2],sys.argv[3]; j=jobs()[f'{S}_{st}']
    r=api('GET',f"{base(j['loc'])}/v1/{j['name']}")
    print(r.get('state'),json.dumps(r.get('completionStats')),json.dumps(r.get('error')))
elif cmd=='collect':
    S,st=sys.argv[2],sys.argv[3]; its={i['id']:i for i in items_of(S)}
    ls=gc(['storage','ls','-r',f'{BUCKET}/runs/{S}_{st}/out/'])
    files=[x for x in ls.stdout.split() if x.endswith('.jsonl')]
    print('output files',files)
    seen=set();rows=[]
    for fn in files:
        txt=gc(['storage','cat',fn],timeout=280).stdout
        for l in txt.splitlines():
            if not l.strip(): continue
            o=json.loads(l)
            try: uri=o['request']['contents'][0]['parts'][0]['fileData']['fileUri']
            except Exception: continue
            stem=uri.rsplit('/',1)[1][:-4]; iid,w=stem.rsplit('_w',1); w=int(w); it=its.get(iid)
            if it is None: continue
            rec=dict(item=iid,w=w,ok=False,result=None,tin=0,tout=0,err='')
            resp=o.get('response') or {}
            u=resp.get('usageMetadata',{}); rec['tin']=u.get('promptTokenCount',0); rec['tout']=u.get('candidatesTokenCount',0)+u.get('thoughtsTokenCount',0)
            if o.get('status'): rec['err']='status:'+str(o['status'])[:200]
            else:
                c=(resp.get('candidates') or [{}])[0]
                text=''.join(p.get('text','') for p in (c.get('content') or {}).get('parts',[]) if not p.get('thought'))
                try: rec['result']=parse(text,[t['term'] for t in it['terms']]); rec['ok']=True
                except Exception as e: rec['err']='bad_json '+repr(e)[:150]; rec['raw']=text[:300]
            rows.append(rec)
    with open(win_file(S,st),'w') as f:
        for r in rows: f.write(json.dumps(r)+'\n')
    have=set()
    try:
        for l in open(SPEND): o=json.loads(l); have.add((o['set'],o['stage'],o['item'],o['w']))
    except FileNotFoundError: pass
    with open(SPEND,'a') as f:
        for r in rows:
            k=(S,st,r['item'],r['w'])
            if k in have: continue
            usd=cost_usd(MODELS[st],r['tin'],r['tout'])
            f.write(json.dumps(dict(ts=time.strftime('%FT%T'),set=S,stage=st,model=MODELS[st],item=r['item'],w=r['w'],ok=r['ok'],in_tok=r['tin'],out_tok=r['tout'],usd=round(usd,6),inr=round(usd*USD_INR,4),basis='UNVERIFIED batch=50% of standard'))+'\n')
    print('windows',len(rows),'ok',sum(r['ok'] for r in rows),'expected',sum(len(i['windows']) for i in its.values()) if st=='h' else '(escalated only)','spent INR %.2f'%spent_inr())
elif cmd=='label':
    sets=sys.argv[2].split(','); rows=[];tsv=[]
    for S in sets:
        H,hc=agg(S,'h'); N,nc=agg(S,'n'); esc=escalation(S)
        for it in items_of(S):
            iid=it['id']; e=esc.get(iid); reasons=list(e) if e else []
            if not it['windows']: reasons=['no_speech_after_vad']
            nn=(N or {}).get(iid) if e else None
            for t in it['terms']:
                h=(H or {}).get(iid,{}).get(t['term']); n=nn.get(t['term']) if nn else None
                f=n if e else h
                fs=f['spoken'] if f else None
                if fs=='yes' and t['role']!='decoy': tu='positive'
                elif t['role']=='decoy' and fs is not None and fs!='yes': tu='negative'
                elif e and n and n['spoken']=='no' and t['role']!='decoy': tu='negative_confirmed'
                else: tu='exclude'
                rows.append(dict(consult_uid=it['consult_uid'],term=t['term'],type=t['type'],role=t['role'],aliases=t['aliases'],hydrogen_spoken=h['spoken'] if h else None,neon_spoken=n['spoken'] if n else None,final_spoken=fs,t_sec=(f or {}).get('t_sec'),heard_as=(f or {}).get('heard_as',''),escalated=bool(e),escalation_reasons=reasons if e else [],train_use=tu,set=S,item=iid))
            tsv.append((it['consult_uid'],round(it['audio_s']/60,2),round(it['speech_s']/60,2),len(it['terms']),'1' if e else '0',','.join(reasons)))
    with open(OUT+'/labels.jsonl','w') as f:
        for r in rows: f.write(json.dumps(r)+'\n')
    with open(OUT+'/consults.tsv','w') as f:
        f.write('consult_uid\taudio_min\tspeech_min_after_vad\tn_terms\tescalated\treasons\n')
        for r in tsv: f.write('\t'.join(map(str,r))+'\n')
    import collections; c=collections.Counter(r['train_use'] for r in rows)
    print('consults',len(tsv),'terms',len(rows),dict(c),'escalated',sum(1 for r in tsv if r[4]=='1'))
elif cmd=='pilot':
    import collections
    BB=os.path.expanduser('~/oc/fable/labelbake-20261204/')
    def load(m): return {(r['item'],r['term']):r for r in map(json.loads,open(BB+f'results_{m}.jsonl')) if r['kind']=='consult'}
    On,Cb,Nn,Ar=load('gemini-4-hydrogen'),load('gemini-4-carbon'),load('gemini-4-neon'),load('gemini-4-argon')
    rows=[json.loads(l) for l in open(OUT+'/labels.jsonl') if json.loads(l)['set']=='pilot']
    keys=[k for k in On if k in Cb and k in Nn and k in Ar]
    yn=lambda r:r['spoken']=='yes'
    REF={k:(yn(Cb[k])+yn(Nn[k])+yn(Ar[k]))>=2 for k in keys}
    its=items_of('pilot'); H,_=agg('pilot','h')
    n=a3=ab=0;diff=collections.Counter()
    for it in its:
        for t in it['terms']:
            k=(it['id'],t['term']); b=H[it['id']].get(t['term'],{}).get('spoken')
            if k not in On: continue
            o=On[k]['spoken']; n+=1;a3+=(b==o);ab+=((b=='yes')==(o=='yes'))
            if b!=o: diff[(o,b)]+=1
    idk={it['consult_uid']:it['id'] for it in its}
    role={(it['id'],t['term']):t['role'] for it in its for t in it['terms']}
    pos=[r for r in rows if r['train_use']=='positive']
    tp=sum(1 for r in pos if REF.get((idk[r['consult_uid']],r['term'])))
    refpos=sum(1 for k,v in REF.items() if v and role.get(k)!='decoy')
    esc=len({r['consult_uid'] for r in rows if r['escalated']}); nc=len({r['consult_uid'] for r in rows})
    out=dict(n_compared=n,agree_3class=a3/n,agree_yes_vs_not=ab/n,disagree=[[list(k),v] for k,v in diff.items()],positives=len(pos),pos_tp=tp,precision=tp/len(pos) if pos else None,ref_positive_nondecoy=refpos,recall=tp/refpos if refpos else None,escalated=esc,consults=nc,esc_rate=esc/nc,gate=bool(a3/n>=0.90 and (tp/len(pos) if pos else 0)>=0.97))
    json.dump(out,open(OUT+'/pilot.json','w'),indent=1); print(json.dumps(out))
