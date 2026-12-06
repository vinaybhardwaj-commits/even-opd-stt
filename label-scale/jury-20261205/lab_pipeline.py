# v2 accuracy-first labelling. usage:
#   pipeline.py mkreq SET STAGE | submit SET STAGE [LOC] | poll SET STAGE | collect SET STAGE | need SET | label SET[,SET] | pilot
# STAGE h = Hydrogen (every consult), n = Neon (every consult), c = Carbon (only consults where h and n disagree on any term)
# Requests are built only for windows that have no ok result yet (retry-safe). Batch job key = SET_STAGE_<attempt>.
import sys,os,json,time,subprocess,urllib.request,urllib.error,collections
sys.path.insert(0,os.path.expanduser('~/oc/fable/labelrun-v2-20261205'))
from common import *
def items_of(s): return json.load(open(f'{OUT}/items_{s}.json'))['items']
def jobs():
    try: return json.load(open(OUT+'/jobs.json'))
    except Exception: return {}
def save_jobs(J):
    json.dump(J,open(OUT+'/jobs.json.tmp','w')); os.replace(OUT+'/jobs.json.tmp',OUT+'/jobs.json')
def base(loc): return 'https://aiplatform.googleapis.com' if loc=='global' else f'https://{loc}-aiplatform.googleapis.com'
def api(method,url,body=None):
    req=urllib.request.Request(url,method=method,data=json.dumps(body).encode() if body is not None else None,headers={'Authorization':'Bearer '+token(),'Content-Type':'application/json'})
    try: return json.load(urllib.request.urlopen(req,timeout=120))
    except urllib.error.HTTPError as e: raise SystemExit('HTTP %s %s'%(e.code,e.read().decode()[:600]))
def win_file(S,st): return f'{OUT}/win_{S}_{st}.jsonl'
def load_recs(S,st):
    recs={}
    try:
        for l in open(win_file(S,st)):
            o=json.loads(l)
            if (o['item'],o['w']) not in recs or o['ok']: recs[(o['item'],o['w'])]=o
    except FileNotFoundError: pass
    return recs
def agg(S,st):
    """per item: term->{spoken,t_sec(original consult timeline),heard_as}; completeness per item"""
    its={i['id']:i for i in items_of(S)}; recs=load_recs(S,st)
    if not recs: return None,None
    res={};comp={}
    for iid,it in its.items():
        if not it['windows']: res[iid]={};comp[iid]=False;continue
        ok=True;lab={t['term']:[] for t in it['terms']}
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
def disagree_ids(S):
    """consults needing Carbon: h and n both complete and one says yes, other no/unsure, on any term"""
    H,hc=agg(S,'h'); N,nc=agg(S,'n'); ids={}
    if H is None or N is None: return ids
    for it in items_of(S):
        i=it['id']
        if not it['windows'] or not hc.get(i) or not nc.get(i): continue
        for t in it['terms']:
            if (H[i][t['term']]['spoken']=='yes')!=(N[i][t['term']]['spoken']=='yes'): ids[i]=1; break
    return ids
def stage_ids(S,st):
    its=items_of(S)
    if st=='c': d=disagree_ids(S); its=[i for i in its if i['id'] in d]
    return [i for i in its if i['windows']]
def missing_windows(S,st):
    recs=load_recs(S,st); out=[]
    for it in stage_ids(S,st):
        for wi,w in enumerate(it['windows']):
            r=recs.get((it['id'],wi))
            if not r or not r['ok']: out.append((it,wi,w))
    return out
def observed_out_per_window(st):
    n=t=0
    try:
        for l in open(SPEND):
            o=json.loads(l)
            if o['stage']==st and o['ok']: n+=1;t+=o['out_tok']
    except FileNotFoundError: pass
    return (t/n) if n>=20 else None
DEF_OUT={'h':3500,'n':9000,'c':11000}
def est_cost_inr(st,wins):
    m=MODELS[st]; tin=sum((w['cend']-w['cstart'])*26+700 for _,_,w in wins)
    per=observed_out_per_window(st) or DEF_OUT[st]; tout=len(wins)*per*1.3
    return cost_usd(m,tin,tout)*USD_INR
def inflight_inr():
    """estimate for submitted-but-uncollected jobs (not yet in spend.jsonl)"""
    J=jobs(); tot=0.0
    per={'h':2.5,'n':10.0,'c':13.0}
    for k,j in J.items():
        if j.get('collected'): continue
        st=k.split('_')[1]; p=f'{OUT}/in_{k}.jsonl'
        try: n=sum(1 for _ in open(p))
        except Exception: continue
        tot+=n*per.get(st,10.0)
    return tot
def guard(extra):
    sp=spent_inr(); fl=inflight_inr()
    if sp+fl+extra>CAP_INR-SAFETY_INR: raise SystemExit('CAP GUARD: spent %.0f + in-flight est %.0f + est %.0f > cap %.0f - safety %.0f; stop'%(sp,fl,extra,CAP_INR,SAFETY_INR))
CHUNK=int(os.environ.get('CHUNK','40'))
def attempt_no(S,st):
    J=jobs(); return len({k.split('_')[2].split('.')[0] for k in J if k.startswith(f'{S}_{st}_')})
def attempt_keys(S,st,a):
    J=jobs(); return [k for k in J if k==f'{S}_{st}_{a}' or k.startswith(f'{S}_{st}_{a}.')]
cmd=sys.argv[1]
if cmd=='mkreq':
    S,st=sys.argv[2],sys.argv[3]
    miss=missing_windows(S,st); e=est_cost_inr(st,miss)
    print('requests for',len(miss),'windows; est cost INR %.0f (1.3x out margin); spent %.1f'%(e,spent_inr()))
    if not miss: print('NOTHING TO DO'); sys.exit(0)
    guard(e)
    a=attempt_no(S,st)+1
    chunks=[miss[i:i+CHUNK] for i in range(0,len(miss),CHUNK)]
    for k,ch in enumerate(chunks):
        name=f'{S}_{st}_{a}' if len(chunks)==1 else f'{S}_{st}_{a}.{k}'; p=f'{OUT}/in_{name}.jsonl'
        with open(p,'w') as f:
            for it,wi,w in ch:
                terms=[t['term'] for t in it['terms']]
                prompt=PROMPT.replace('{{TERMS}}',json.dumps(terms,ensure_ascii=False,indent=0))
                f.write(json.dumps({'request':{'contents':[{'role':'user','parts':[{'fileData':{'mimeType':'audio/mp3','fileUri':w['uri']}},{'text':prompt}]}],'generationConfig':{'temperature':0,'maxOutputTokens':32768}}})+'\n')
        r=gc(['storage','cp',p,f'{BUCKET}/runs2/{name}/in.jsonl']); print('attempt',a,name,'upload rc',r.returncode)
elif cmd=='submit':
    S,st=sys.argv[2],sys.argv[3]; loc=sys.argv[4] if len(sys.argv)>4 else 'global'; m=MODELS[st]; a=attempt_no(S,st)+1
    names=[f'{S}_{st}_{a}'] if os.path.exists(f'{OUT}/in_{S}_{st}_{a}.jsonl') else sorted([os.path.basename(x)[3:-6] for x in __import__('glob').glob(f'{OUT}/in_{S}_{st}_{a}.*.jsonl')],key=lambda n:int(n.split('.')[1]))
    for name in names:
        body={'displayName':f'eta-labels2-{name}','model':f'publishers/google/models/{m}','inputConfig':{'instancesFormat':'jsonl','gcsSource':{'uris':[f'{BUCKET}/runs2/{name}/in.jsonl']}},'outputConfig':{'predictionsFormat':'jsonl','gcsDestination':{'outputUriPrefix':f'{BUCKET}/runs2/{name}/out/'}}}
        r=api('POST',f'{base(loc)}/v1/projects/{PROJECT}/locations/{loc}/batchPredictionJobs',body)
        J=jobs(); J[name]=dict(name=r['name'],loc=loc,model=m,submitted=time.strftime('%FT%T')); save_jobs(J); print('submitted',name,r['name'],r.get('state'))
elif cmd=='poll':
    S,st=sys.argv[2],sys.argv[3]; a=attempt_no(S,st); J=jobs(); keys=attempt_keys(S,st,a); states=[]
    for k in keys:
        r=api('GET',f"{base(J[k]['loc'])}/v1/{J[k]['name']}"); states.append((r.get('state'),r.get('completionStats'),r.get('error')))
    ok=[x for x in states if x[0] in ('JOB_STATE_SUCCEEDED','JOB_STATE_PARTIALLY_SUCCEEDED')]
    bad=[x for x in states if x[0] in ('JOB_STATE_FAILED','JOB_STATE_CANCELLED','JOB_STATE_EXPIRED')]
    if bad: print('JOB_STATE_FAILED',len(bad),'of',len(states),json.dumps(bad[0]))
    elif len(ok)==len(states): print('JOB_STATE_SUCCEEDED',len(states),'jobs')
    else: print('JOB_STATE_RUNNING',len(ok),'of',len(states),'jobs done; states',dict(collections.Counter(x[0] for x in states)))
elif cmd=='collect':
    S,st=sys.argv[2],sys.argv[3]; a=attempt_no(S,st); its={i['id']:i for i in items_of(S)}
    files=[]
    for k in attempt_keys(S,st,a):
        ls=gc(['storage','ls','-r',f'{BUCKET}/runs2/{k}/out/']); files+=[x for x in ls.stdout.split() if x.endswith('.jsonl')]
    rows=[]
    for fn in files:
        txt=gc(['storage','cat',fn],timeout=280).stdout
        for l in txt.splitlines():
            if not l.strip(): continue
            o=json.loads(l)
            try: uri=o['request']['contents'][0]['parts'][0]['fileData']['fileUri']
            except Exception: continue
            stem=uri.rsplit('/',1)[1][:-4]; iid,w=stem.rsplit('_w',1); w=int(w); it=its.get(iid)
            if it is None: continue
            rec=dict(item=iid,w=w,ok=False,result=None,tin=0,tout=0,err='',attempt=a)
            resp=o.get('response') or {}
            u=resp.get('usageMetadata',{}); rec['tin']=u.get('promptTokenCount',0); rec['tout']=u.get('candidatesTokenCount',0)+u.get('thoughtsTokenCount',0)
            if o.get('status'): rec['err']='status:'+str(o['status'])[:200]
            else:
                c=(resp.get('candidates') or [{}])[0]
                text=''.join(p.get('text','') for p in (c.get('content') or {}).get('parts',[]) if not p.get('thought'))
                try: rec['result']=parse(text,[t['term'] for t in it['terms']]); rec['ok']=True
                except Exception as e: rec['err']='bad_json '+repr(e)[:150]; rec['raw']=text[:300]
            rows.append(rec)
    with open(win_file(S,st),'a') as f:
        for r in rows: f.write(json.dumps(r)+'\n')
    have=set()
    try:
        for l in open(SPEND): o=json.loads(l); have.add((o['set'],o['stage'],o['item'],o['w'],o.get('attempt')))
    except FileNotFoundError: pass
    with open(SPEND,'a') as f:
        for r in rows:
            if (S,st,r['item'],r['w'],a) in have: continue
            usd=cost_usd(MODELS[st],r['tin'],r['tout']); std=usd/BATCH_FACTOR
            f.write(json.dumps(dict(ts=time.strftime('%FT%T'),set=S,stage=st,model=MODELS[st],item=r['item'],w=r['w'],attempt=a,ok=r['ok'],in_tok=r['tin'],out_tok=r['tout'],usd=round(usd,6),inr=round(usd*USD_INR,4),inr_if_standard_price=round(std*USD_INR,4),basis='UNVERIFIED batch=50% of standard list price'))+'\n')
    J=jobs()
    for k in attempt_keys(S,st,a): J[k]['collected']=True
    save_jobs(J)
    print('attempt',a,'windows',len(rows),'ok',sum(r['ok'] for r in rows),'still missing',len(missing_windows(S,st)),'spent INR %.2f'%spent_inr())
elif cmd=='need':
    S=sys.argv[2]
    for st in 'hnc': print(st,len(stage_ids(S,st)),'consults',len(missing_windows(S,st)),'windows missing')
elif cmd=='label':
    from rapidfuzz import fuzz
    import re
    sets=sys.argv[2].split(','); rows=[];tsv=[]
    PM=json.load(open(OUT+'/patient_map.json')); DS=json.load(open(OUT+'/decoy_sources.json'))
    M=json.load(open(OUT+'/stem_map.json')); cu2stem={v[0]:(k,v[1]) for k,v in M.items()}
    PLAN={e['consult_uid']:e for e in json.load(open(OUT+'/plan.json'))}
    R0=os.path.expanduser('~/eta-data/prod-scribe-clips/vZmEPseTKP3vS3DrZzrv/')
    def sa_entries(cu):
        f=None
        if cu in cu2stem: f=R0+cu2stem[cu][1]+'/'+cu2stem[cu][0]+'.transcript.json'
        elif cu in PLAN and PLAN[cu]['audio']['kind']=='webm': f=PLAN[cu]['audio']['path'][:-5]+'.transcript.json'
        if not f or not os.path.exists(f): return None
        try: d=json.load(open(f))
        except Exception: return None
        return [(e.get('start_s') or 0,(e.get('text') or '').lower()) for k in ('entries','english_entries') for e in d.get(k,[])]
    def nm(s): return re.sub(r'\s+',' ',re.sub(r'[^a-z0-9 +]',' ',(s or '').lower())).strip()
    for S in sets:
        R={st:agg(S,st) for st in 'hnc'}; D=disagree_ids(S)
        for it in items_of(S):
            iid=it['id']; src=it.get('source','prod_scribe'); cu=it['consult_uid']; pk=PM.get(cu)
            tb=iid in D
            res={st:((R[st][0] or {}).get(iid) if (R[st][0] is not None and (st!='c' or tb)) else None) for st in 'hnc'}
            ran=[st for st in 'hnc' if res[st]]
            c=res['c']
            complete=bool(it['windows']) and bool((R['h'][1] or {}).get(iid)) and bool((R['n'][1] or {}).get(iid)) and (not tb or bool((R['c'][1] or {}).get(iid)))
            # F4 dup and F3 same-patient decoys
            seen=set(); skip={}
            for t in it['terms']:
                k=nm(t['term'])
                if k in seen: skip[t['term']]='dup'; continue
                seen.add(k)
                if t['role']=='decoy' and pk and any(PM.get(x)==pk for x in DS.get(k,[])): skip[t['term']]='same_patient_decoy'
            canary=False
            if complete:
                for t in it['terms']:
                    if t['role']=='decoy' and t['term'] not in skip and any(res[m][t['term']]['spoken']=='yes' for m in ran): canary=True
            SA=sa_entries(cu); npos=0
            for t in it['terms']:
                g=lambda m,k:(res[m][t['term']][k] if res[m] else None)
                fs=None;ts=None;ha='';tu='exclude';reason=None;target=None;tconf=False
                if t['term'] in skip: reason=skip[t['term']]
                elif not complete: reason='incomplete'
                else:
                    sp=[g(m,'spoken') for m in ran]; ny=sum(x=='yes' for x in sp)
                    if ny>=2 and g('n','spoken')=='yes': fs='yes'
                    elif all(x=='no' for x in sp): fs='no'
                    else: fs='unsure'
                    if g('n','spoken')=='yes': ts,ha=g('n','t_sec'),g('n','heard_as')
                    elif c is not None: ts,ha=g('c','t_sec'),g('c','heard_as')
                    if canary: reason='canary_hit'
                    elif fs=='yes' and t['role']!='decoy':
                        if t['type'] in ('drug','test'): target=t['term']
                        else:
                            ha1=(ha or '').strip()
                            target=ha1 if ha1 and len(ha1.split())<=5 else None
                        if target is None: reason='not_speakable'
                        elif ts is None: reason='no_time'; target=None
                        else:
                            tu='positive'
                            if SA:
                                al=[a for a in t['aliases']+[t['term'].lower()] if len(a)>=4]
                                hits=[s for s,tx in SA if any(fuzz.partial_ratio(a,tx)>=85 for a in al)]
                                if hits and min(abs(ts-s) for s in hits)>120: tconf=True
                    elif t['role']=='decoy' and fs=='no': tu='negative'
                    elif t['role']!='decoy' and fs=='no': tu='negative_confirmed'
                    elif t['role']=='decoy': reason='decoy_spoken' if fs=='yes' else 'unsure'
                    else: reason='unsure'
                npos+=(tu=='positive')
                rows.append(dict(consult_uid=cu,patient_key=pk,source=src,set=S,item=iid,term=t['term'],type=t['type'],role=t['role'],aliases=t['aliases'],term_sources=t.get('sources'),
                    hydrogen_spoken=g('h','spoken'),hydrogen_t_sec=g('h','t_sec'),hydrogen_heard_as=g('h','heard_as'),
                    neon_spoken=g('n','spoken'),neon_t_sec=g('n','t_sec'),neon_heard_as=g('n','heard_as'),
                    carbon_spoken=g('c','spoken'),carbon_t_sec=g('c','t_sec'),carbon_heard_as=g('c','heard_as'),
                    final_spoken=fs,t_sec=ts,heard_as=ha,target_text=target if tu=='positive' else None,time_conflict=tconf,tiebreak_used=tb,canary_hit=canary,complete=bool(complete),train_use=tu,exclude_reason=reason if tu=='exclude' else None))
            tsv.append((cu,src,round(it['audio_s']/60,2),round(it['speech_s']/60,2),len(it['terms']),npos,'1' if canary else '0','1' if tb else '0','1' if complete else '0',S,iid,pk or ''))
    with open("/home/eta/oc/fable/jury-20261205/labels_snapshot.jsonl","w") as f:
        for r in rows: f.write(json.dumps(r)+'\n')
    with open("/home/eta/oc/fable/jury-20261205/consults_snapshot.tsv","w") as f:
        f.write('consult_uid\tsource\taudio_min\tspeech_min\tn_terms\tn_positive\tcanary_hit\ttiebreak_used\tcomplete\tset\titem\tpatient_key\n')
        for r in tsv: f.write('\t'.join(map(str,r))+'\n')
    c=collections.Counter(r['train_use'] for r in rows); print('consults',len(tsv),'terms',len(rows),dict(c),'canary consults',sum(1 for r in tsv if r[6]=='1'),'tiebreak',sum(1 for r in tsv if r[7]=='1'),'incomplete',sum(1 for r in tsv if r[8]=='0'),'exclude reasons',dict(collections.Counter(r['exclude_reason'] for r in rows if r['train_use']=='exclude')),'time_conflict',sum(r['time_conflict'] for r in rows))
elif cmd=='split':
    import random
    rows=[l.rstrip('\n').split('\t') for l in open(OUT+'/consults.tsv')][1:]
    groups=collections.defaultdict(list)
    for r in rows: groups[r[11] or ('solo:'+r[0])].append(r)
    keys=sorted(groups); random.Random(20261205).shuffle(keys)
    n=len(rows); tgt={'train':0.8*n,'dev':0.1*n,'test':0.1*n}; cnt=collections.Counter(); asg={}
    for k in keys:
        # fill dev, then test until their targets, rest train
        sp='dev' if cnt['dev']<tgt['dev'] else 'test' if cnt['test']<tgt['test'] else 'train'
        asg[k]=sp; cnt[sp]+=len(groups[k])
    with open(OUT+'/split.tsv','w') as f:
        f.write('consult_uid\tsource\tpatient_key\tsplit\n')
        for k in keys:
            for r in groups[k]: f.write(f'{r[0]}\t{r[1]}\t{r[11]}\t{asg[k]}\n')
    chk=collections.defaultdict(set)
    for k,sp in asg.items(): chk[k].add(sp)
    print('split rows',n,dict(cnt),'patients',len(keys),'patients in >1 split',sum(1 for v in chk.values() if len(v)>1))
elif cmd=='pilot':
    BB=os.path.expanduser('~/oc/fable/labelbake-20261204/')
    def load(m): return {(r['item'],r['term']):r for r in map(json.loads,open(BB+f'results_{m}.jsonl')) if r['kind']=='consult'}
    Cb,Ar=load('gemini-4-carbon'),load('gemini-4-argon')
    rows=[r for r in map(json.loads,open(OUT+'/labels.jsonl')) if r['set']=='pilot']
    REF={}
    for k in Cb:
        if k in Ar:
            a,b=Cb[k]['spoken']=='yes',Ar[k]['spoken']=='yes'
            an,bn=Cb[k]['spoken']=='no',Ar[k]['spoken']=='no'
            if a and b: REF[k]='yes'
            elif an and bn: REF[k]='no'
    pos=[r for r in rows if r['train_use']=='positive']
    scored=[r for r in pos if (r['item'],r['term']) in REF]
    dropped=len(pos)-len(scored)
    tp=sum(1 for r in scored if REF[(r['item'],r['term'])]=='yes')
    nd={(x['item'],x['term']) for x in rows if x['role']!='decoy'}
    refpos=sum(1 for k,v in REF.items() if v=='yes' and k in nd)
    tp_rec=sum(1 for r in pos if REF.get((r['item'],r['term']))=='yes')
    fp=[(r['item'],r['term'],r['role']) for r in scored if REF[(r['item'],r['term'])]=='no']
    nc=len({r['item'] for r in rows}); canary=len({r['item'] for r in rows if r['canary_hit']}); tb=len({r['item'] for r in rows if r['tiebreak_used']})
    out=dict(consults=nc,positives=len(pos),scored=len(scored),dropped_no_ref_consensus=dropped,pos_tp=tp,precision=tp/len(scored) if scored else None,ref_positive_nondecoy=refpos,recall=tp_rec/refpos if refpos else None,false_positive_terms=fp,canary_consults=canary,tiebreak_consults=tb,gate=bool(scored and tp/len(scored)>=0.97),note='REF = Carbon AND Argon (bake-off) both yes -> yes, both no -> no, disagreement dropped; Neon excluded from the reference. Labeller still shares Carbon with the reference, so precision remains somewhat optimistic. Gate: precision >= 97%.')
    json.dump(out,open(OUT+'/pilot.json','w'),indent=1); print(json.dumps(out))
