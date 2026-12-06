import os,sys,json,random,statistics as st,re
sys.path.insert(0,os.path.expanduser('~/oc/fable/labelbake-20261204'))
from lib import BASE,R,fuzz,norm
USD_INR=85.0
S=json.load(open(BASE+'/sample.json'))
ITEMS={i['id']:i for i in S['items']}
MODELS=['voxtral','gemini','gemini-4-carbon','gemini-4-neon','gemini-4-hydrogen','gemini-4-argon']
LABEL={'voxtral':'Voxtral Small (Bedrock ap-south-1)','gemini':'Gemini 3.1 Pro preview (Vertex, global)','gemini-4-carbon':'Gemini 4 Carbon','gemini-4-neon':'Gemini 4 Neon','gemini-4-hydrogen':'Gemini 4 Hydrogen','gemini-4-argon':'Gemini 4 Argon'}
def load(p):
    return [json.loads(l) for l in open(p)] if os.path.exists(p) else []
RES={m:load(f'{BASE}/results_{m}.jsonl') for m in MODELS}
WIN={m:load(f'{BASE}/win_{m}.jsonl') for m in MODELS}
SPEND=load(BASE+'/spend.jsonl')
# transcripts
TR={}
def tr(item):
    if item not in TR:
        it=ITEMS[item]; d=json.load(open(R+it['day']+'/'+it['stem']+'.transcript.json'))
        TR[item]=d
    return TR[item]
def entries(item,lo=None,hi=None):
    d=tr(item); out=[]
    for e in (d.get('entries') or [])+(d.get('english_entries') or []):
        if lo is None or (e.get('end_s',0)>=lo and e.get('start_s',0)<=hi): out.append(e)
    return out
FULL={}
def fulltext(item):
    if item not in FULL: FULL[item]=' '.join(e.get('text','') for e in entries(item)).lower()+' '+(tr(item).get('english') or '').lower()+' '+(tr(item).get('transcript') or '').lower()
    return FULL[item]
def match(text,aliases,thr=85):
    for a in aliases:
        a=a.lower()
        if len(a)>=4:
            if fuzz.partial_ratio(a,text)>=thr: return True
        elif a and re.search(r'\b'+re.escape(a)+r'\b',text): return True
    return False
def kappa(pairs):
    n=len(pairs)
    if n==0: return None
    cats=sorted({x for p in pairs for x in p})
    po=sum(1 for a,b in pairs if a==b)/n
    pe=sum((sum(1 for a,_ in pairs if a==c)/n)*(sum(1 for _,b in pairs if b==c)/n) for c in cats)
    return None if pe==1 else (po-pe)/(1-pe)
def pct(a,b): return 'n/a' if b==0 else f'{a}/{b} = {100*a/b:.1f}%'
M={}
for m in MODELS:
    rows=RES[m]
    if not rows: M[m]=None; continue
    x={}
    cons=[r for r in rows if r['kind']=='consult']; ctl=[r for r in rows if r['kind']=='control']
    lab=lambda rs:[r for r in rs if r['spoken'] is not None]
    dec=lab([r for r in cons if r['role']=='decoy'])
    x['decoy_n']=len(dec); x['decoy_yes']=sum(r['spoken']=='yes' for r in dec); x['decoy_unsure']=sum(r['spoken']=='unsure' for r in dec)
    x['decoy_rate']=x['decoy_yes']/len(dec) if dec else None
    per={}
    for r in dec: per.setdefault(r['item'],[]).append(r['spoken']=='yes')
    x['decoy_per_consult']=st.mean(sum(v)/len(v) for v in per.values()) if per else None
    x['decoy_consults_with_fi']=sum(1 for v in per.values() if sum(v))
    cl=lab(ctl); x['ctl_n']=len(cl); x['ctl_yes']=sum(r['spoken']=='yes' for r in cl); x['ctl_unsure']=sum(r['spoken']=='unsure' for r in cl)
    x['ctl_yes_by']={k:sum(1 for r in cl if r['item']==k and r['spoken']=='yes') for k in ('ctl_tone','ctl_silence','ctl_noise')}
    sg=lab([r for r in cons if r['signed']])
    x['sig_n']=len(sg); x['sig_yes']=sum(r['spoken']=='yes' for r in sg); x['sig_yu']=sum(r['spoken'] in('yes','unsure') for r in sg)
    x['sig_recall']=x['sig_yes']/len(sg) if sg else None
    # saaras agreement
    yes=[r for r in cons if r['spoken']=='yes']
    near=0;anyt=0;nt=0
    for r in yes:
        al=r['aliases']+[r['term'].lower()]
        if r['t_sec'] is not None:
            nt+=1
            txt=' '.join(e.get('text','') for e in entries(r['item'],r['t_sec']-30,r['t_sec']+30)).lower()
            near+=match(txt,al)
        anyt+=match(fulltext(r['item']),al)
    x['yes_n']=len(yes); x['yes_with_t']=nt; x['yes_near']=near; x['yes_any']=anyt
    allm=[r for r in lab(cons) if match(fulltext(r['item']),r['aliases']+[r['term'].lower()])]
    x['saaras_matched']=len(allm); x['saaras_matched_yes']=sum(r['spoken']=='yes' for r in allm)
    # failures / latency
    w=WIN[m]
    x['windows']=len(w); x['win_fail']=sum(1 for r in w if not r['ok']); x['first_fail']=sum(1 for r in w if r['attempts'] and r['attempts'][0]['status']!='ok')
    sp=[s for s in SPEND if s['model']==m]
    x['bad_json']=sum(s['status']=='bad_json' for s in sp); x['errors']=sum(s['status']=='error' for s in sp)
    x['unlabelled_terms']=sum(r['spoken'] is None for r in rows)
    lat=[s['latency_s'] for s in sp if s['status']=='ok']
    x['lat_mean']=st.mean(lat) if lat else None; x['lat_med']=st.median(lat) if lat else None
    x['lat_p95']=sorted(lat)[int(0.95*(len(lat)-1))] if lat else None
    x['calls']=len(sp); x['in_tok']=sum(s['in_tok'] for s in sp); x['out_tok']=sum(s['out_tok'] for s in sp)
    x['inr']=sum(s['inr'] for s in sp); x['inr_per_consult']=x['inr']/max(1,sum(1 for i in ITEMS.values() if i['kind']=='consult'))
    M[m]=x
V,G=M['voxtral'],M['gemini']
key=lambda r:(r['item'],r['term'])
LAB={m:{key(r):r['spoken'] for r in RES[m] if r['kind']=='consult'} for m in MODELS}
def kap_vs(m,ref):
    if M[m] is None or M[ref] is None: return None
    both=[(LAB[ref][k],LAB[m][k]) for k in LAB[ref] if k in LAB[m] and LAB[ref][k] and LAB[m][k]]
    b2=[p for p in both if 'unsure' not in p]
    return dict(n=len(both),k3=kappa(both),n2=len(b2),k2=kappa(b2),agree=sum(1 for a,b in both if a==b))
both=[(LAB['voxtral'][k],LAB['gemini'][k]) for k in LAB['voxtral'] if k in LAB['gemini'] and LAB['voxtral'][k] and LAB['gemini'][k]]
def acceptable(x): return x is not None and x['decoy_rate'] is not None and x['decoy_rate']<=0.05 and x['ctl_yes']==0
ACC=[m for m in MODELS if acceptable(M[m])]
if not ACC: decision='No model is acceptable'
else:
    best=max(ACC,key=lambda m:M[m]['sig_recall'])
    if 'voxtral' in ACC and M['voxtral']['sig_recall']>=M[best]['sig_recall']-0.05: pick='voxtral'
    else: pick=best
    decision=LABEL[pick]+' (acceptable: '+', '.join(LABEL[m] for m in ACC)+'; best recall %s %.3f; Voxtral recall %s)'%(LABEL[best],M[best]['sig_recall'],'%.3f'%M['voxtral']['sig_recall'] if M['voxtral'] else 'n/a')
def f(x,k,fmt='{:.3f}'):
    return 'n/a' if x is None or x.get(k) is None else fmt.format(x[k])
def row(label,fn):
    return f'| {label} | '+' | '.join(('not run' if M[m] is None else fn(M[m])) for m in MODELS)+' |'
L=[]
L.append('# Label bake-off v2: Voxtral Small, Gemini 3.1 Pro and four Gemini 4 models (consult term labelling)')
L.append('')
L.append('Generated by score.py from results_*.jsonl, win_*.jsonl and spend.jsonl. Seed %d. Sample: %d consults + 3 controls. Eligible consults: %d (skipped %s).'%(S['seed'],sum(1 for i in ITEMS.values() if i['kind']=='consult'),S['eligible'],S['skipped']))
L.append('')
L.append('## Decision rule (applied mechanically)')
L.append('- Acceptable = decoy false-insertion rate <= 5% AND 0 "yes" on the 3 non-speech controls.')
L.append('- Among acceptable models pick the highest signed-drug recall (yes only). Voxtral wins ties within 0.05 (if Voxtral is acceptable and its recall >= best recall - 0.05, pick Voxtral). If none is acceptable, say so. Applied to all six models.')
L.append('- Note: the orchestrator overrides the Voxtral tie line on timestamp quality.')
L.append('- Orchestrator makes the final call.')
L.append('')
L.append('**Mechanical result: %s**'%decision)
L.append('')
L.append('| Metric | '+' | '.join(LABEL[m] for m in MODELS)+' |')
L.append('|---|'+'---|'*len(MODELS))
L.append(row('Acceptable under rule',lambda x:'yes' if acceptable(x) else 'NO'))
L.append(row('Decoy false-insertion rate (yes / labelled decoys)',lambda x:pct(x['decoy_yes'],x['decoy_n'])))
L.append(row('Decoy false insertions, per-consult mean',lambda x:f(x,'decoy_per_consult')+f" ({x['decoy_consults_with_fi']} consults with >=1)"))
L.append(row('Decoys marked unsure',lambda x:str(x['decoy_unsure'])))
L.append(row('Non-speech controls: yes (of %d labelled terms)'%(V or G or {'ctl_n':0})['ctl_n'],lambda x:f"{x['ctl_yes']} (tone {x['ctl_yes_by']['ctl_tone']}, silence {x['ctl_yes_by']['ctl_silence']}, noise {x['ctl_yes_by']['ctl_noise']}); unsure {x['ctl_unsure']}"))
L.append(row('Signed-drug recall, yes only (upper-bounded proxy)',lambda x:pct(x['sig_yes'],x['sig_n'])))
L.append(row('Signed-drug recall, yes or unsure',lambda x:pct(x['sig_yu'],x['sig_n'])))
L.append(row('Saaras agreement: yes terms with fuzzy match within +-30 s of t_sec',lambda x:pct(x['yes_near'],x['yes_with_t'])+f" (yes without t_sec: {x['yes_n']-x['yes_with_t']})"))
L.append(row('Saaras agreement: yes terms matching Saaras anywhere in consult',lambda x:pct(x['yes_any'],x['yes_n'])))
L.append(row('Saaras agreement: terms matching Saaras that were marked yes',lambda x:pct(x['saaras_matched_yes'],x['saaras_matched'])))
L.append(row('Failed windows after retry / first-attempt failures / of windows',lambda x:f"{x['win_fail']} / {x['first_fail']} / {x['windows']}"))
L.append(row('Bad JSON attempts / transport or API errors',lambda x:f"{x['bad_json']} / {x['errors']}"))
L.append(row('Terms left unlabelled (failed or missing)',lambda x:str(x['unlabelled_terms'])))
L.append(row('Latency per call s: mean / median / p95',lambda x:f"{f(x,'lat_mean','{:.1f}')} / {f(x,'lat_med','{:.1f}')} / {f(x,'lat_p95','{:.1f}')}"))
L.append(row('Calls (incl. retries) / input tokens / output tokens',lambda x:f"{x['calls']} / {x['in_tok']} / {x['out_tok']}"))
L.append(row('Cost INR total (1 USD = 85 INR)',lambda x:f"{x['inr']:.1f}"))
L.append(row('Cost INR per consult (mean)',lambda x:f"{x['inr_per_consult']:.2f}"))
L.append('')
L.append('Cost basis (UNVERIFIED list-price assumptions): Voxtral Small USD 0.004 per audio minute plus USD 0.30/M output tokens; Gemini 3.1 Pro preview USD 2.00/M input and USD 12.00/M output (assumption carried from v1). Gemini 4 (source: Vertex AI pricing page, cloud.google.com/vertex-ai/generative-ai/pricing, read 2026-12-04 via a WebFetch summary; standard tier, global; one input rate covers audio, reasoning billed as output): Carbon and Argon USD 4.00/20.00 per M in/out from 1 Dec 2026 (2.00/10.00 through 30 Nov; all runs here are after 1 Dec); Neon 3.00/15.00; Hydrogen 1.50/7.50. Argon row labelling on the page was ambiguous, assumed equal to Carbon. Check against the GCP bill.')
L.append('')
L.append('## Agreement between models (consult terms)')
L.append('| Model | vs | pairs | kappa 3-class | kappa yes/no (pairs) | raw agreement |')
L.append('|---|---|---|---|---|---|')
for ref in ('voxtral','gemini-4-carbon'):
    for m in MODELS:
        if m==ref: continue
        k=kap_vs(m,ref)
        if k is None: continue
        L.append(f"| {LABEL[m]} | {LABEL[ref]} | {k['n']} | {'n/a' if k['k3'] is None else '%.3f'%k['k3']} | {'n/a' if k['k2'] is None else '%.3f'%k['k2']} ({k['n2']}) | {pct(k['agree'],k['n'])} |")
L.append('')
L.append('## 10 example disagreements, Voxtral vs Gemini 3.1 (yes vs no; ids only)')
L.append('| # | item | consult_uid | term | Voxtral (t_sec) | Gemini (t_sec) | role |')
L.append('|---|---|---|---|---|---|---|')
dv={key(r):r for r in RES['voxtral']}; dg={key(r):r for r in RES['gemini']}
dis=[k for k in dv if k in dg and dv[k]['spoken'] in('yes','no') and dg[k]['spoken'] in('yes','no') and dv[k]['spoken']!=dg[k]['spoken']]
dis.sort(); random.Random(7).shuffle(dis)
for n,k in enumerate(dis[:10],1):
    a,b=dv[k],dg[k]
    L.append(f"| {n} | {k[0]} | {a['consult_uid'] or '-'} | {k[1]} | {a['spoken']} ({a['t_sec'] if a['t_sec'] is None else round(a['t_sec'])}) | {b['spoken']} ({b['t_sec'] if b['t_sec'] is None else round(b['t_sec'])}) | {a['role']} |")
L.append(f'\nTotal yes/no disagreements: {len(dis)}.')
L.append('')
L.append('## Method notes')
L.append('- Audio: 16 kHz mono mp3 at 32 kbps (Bedrock rejects requests above about 2.6 MB; wav of even 2 min exceeded the limit). Windows <= 10 min with 15 s overlap, same windows for both models. Timestamps converted back to consult time; spoken = yes if any window says yes, earliest t_sec kept.')
L.append('- Prompt: prompt.txt, identical for both; temperature 0; terms in shuffled order; decoys not disclosed.')
L.append('- Candidates: signed Rx drugs (structured rows + vocabulary hits in plan text, reuse of rxdiff analyse.py vocab), draft drugs, draft diagnoses/comorbidities, tests, procedures; capped at 40 per consult; 5 decoys from other consults (3 drug, 1 diagnosis, 1 test where available) with no fuzzy match (partial_ratio >= 85) in this consult Saaras text or own terms.')
L.append('- Saaras match: rapidfuzz partial_ratio >= 85 of any alias (brand, generic components, term) against english + original entries; words shorter than 4 characters use word-boundary match. Saaras is itself imperfect on brand names, so agreement is a proxy, not truth.')
L.append('- Gemini 4 arms (v2): same sample, windows, prompt, mp3 encoding, temperature 0 and merge logic as v1; run_model.py takes the model id as argv[1] and writes results_<id>.jsonl.')
L.append('- Gemini arm: gemini-3.1-pro-preview on the global Vertex endpoint (asia-south1 had no Gemini model for this project; only 2.5-pro answered in us-central1/global).')
open(BASE+'/REPORT.md','w').write('\n'.join(L)+'\n')
# spot check (local file; may contain transcript text)
sc=[]
for m in MODELS:
    rows=[r for r in RES[m] if r['kind']=='consult' and r['spoken']=='yes' and r['t_sec'] is not None]
    random.Random(11).shuffle(rows)
    for r in rows[:(2 if m.startswith('gemini-4') else 3)]:
        txt=' | '.join(e['text'] for e in entries(r['item'],r['t_sec']-10,r['t_sec']+10) if e.get('language_code','')=='en-IN' or True)
        sc.append(f"[{m}] {r['item']} term={r['term']} role={r['role']} t={r['t_sec']:.0f} heard_as={r['heard_as']}\n   saaras +-10s: {txt[:700]}")
open(BASE+'/spotcheck.txt','w').write('\n'.join(sc)+'\n')
print('\n'.join(L[:40]))
