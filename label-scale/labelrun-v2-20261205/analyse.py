import json,glob,os,re,collections as C,html
R=os.path.expanduser('~/eta-data/prod-scribe-clips/vZmEPseTKP3vS3DrZzrv/')
F=json.load(open('fetched.json'));M=json.load(open('stem_map.json'))
STOP=set('tab tabs tablet tablets cap caps capsule capsules syp syrup inj injection cream gel oint ointment drops drop spray sachet powder sr xr er mg mcg gm ml iu forte plus vit vitamin with and oral solution suspension lotion roll chewable oil nasal eye ear for the sos weekly daily once twice medicine medicines supplement supplements unclear name stated local application relief pain injection dose low very'.split())
CONC={'vitd':r'cholecalciferol|vit(amin)?\s*d\d?\b|d3|d rise|uprise|d chole|calcirol|\bd-?rise','b12':r'cobalamin|b12|b-12|meganeuron|neurobion|methylcobal','para':r'paracetamol|acetaminophen|\bdolo\b|crocin|calpol','musclerelax':r'muscle relax|thiocolch|tizanidine|chlorzox|methocarb|eperison|baclofen|myospaz|ultracet','neuropain':r'neuropath|pregabalin|gabapentin|duloxetine|nortriptyline|amitriptyline|meganeuron|nurokind','ppi':r'pantoprazole|rabeprazole|esomeprazole|omeprazole|\bpan\b|sompraz|rablet|razo|pan-?d|hyphenic','calcium':r'calcium|shelcal|calcirol','iron':r'ferrous|\biron\b|tonoferon|ferric|hemap','vitc':r'limcee|ascorbic|vitamin c','multivit':r'multivit|a to z|zincovit|cobadex|octacol|immune','antibiotic':r'amoxicillin|augmentin|azithro|cefix|cefpodox|ciprofloxacin|nitrofurantoin|niftas|doxycycline|antibiotic|linezolid|metronidazole|levofloxacin|ofloxacin|clav','nsaid':r'diclofenac|ibuprofen|etoricoxib|aceclofenac|naproxen|nimesulide|pain relief|analgesic|painkiller|powergesic|volini|amrutanjan|nanofast','topical':r'\bgel\b|ointment|cream|roll on|local application|spray'}
CONC.update({'statin':r'statin|lipicard|fenofibrate|cholesterol|lipid|roseday|rosuvas|atorva','bp':r'telmisartan|amlodipine|losartan|olmesartan|metoprolol|atenolol|bisoprolol|ramipril|chlorthalidone|hydrochlorothiazide|\bbp\b|blood pressure|antihypertens|hypertension','diab':r'metformin|glycomet|glimepiride|gliclazide|sitagliptin|vildagliptin|teneligliptin|empagliflozin|dapagliflozin|diabet|sugar tablet|insulin','cold':r'montelukast|montair|bilastine|levocetirizine|cetirizine|sinarest|fexofenadine|antihistamin|cold|allerg|ambrolite|ambroxol|cough|expector|bromhexine','steroid':r'defcort|deflazacort|prednisolone|methylpred|steroid|dexameth','probio':r'enterogermina|probiotic|sporlac|lactobac|loose motion|diarrh','thyroid':r'thyroxine|eltroxin|thyronorm|levothyrox'})
CRE={k:re.compile(v,re.I) for k,v in CONC.items()}
def strip(t): return html.unescape(re.sub(r'<[^>]+>',' ',t or '')).lower()
def toks(t): return {w for w in re.findall(r'[a-z]{4,}',t.lower()) if w not in STOP}
def tags(t):
    t=t.lower();s={'c:'+k for k,r in CRE.items() if r.search(t)};return s|{'t:'+w for w in toks(t)}
# vocab tokens
vt=C.Counter()
for v in F['vocab']:
    for w in toks((v['g'] or '').split('+')[0].split('(')[0]+' '+(v['b'] or '').split()[0] if v['b'] else (v['g'] or '')): vt[w]+=v['n']
VOC={w for w,n in vt.items() if n>=5 and len(w)>=5}
# drop vocab tokens that are plain english risk: require present as first generic/brand word
DF=C.Counter()
for _stem,(_cu,_day) in M.items():
    _d=json.load(open(R+_day+'/prescriptions/'+_stem+'.prescription.json'))
    DF.update(set(re.findall(r'[a-z]{4,}',' '.join(strip(x.get('management_plan','')) for x in _d['prescription']['general_practitioner_prescription'].get('plan_of_management',[])))))
for _r in F['rx']:
    try: DF.update(set(re.findall(r'[a-z]{4,}',' '.join(strip(x.get('management_plan','')) for x in json.loads(_r['pom'] or '[]')))))
    except Exception: pass
VOC={w for w in VOC if DF[w]<8 or any(r.search(w) for r in CRE.values())}
VOC-={"clear","evening","ankle","mildly","normal","after","morning","night","every","daily","mild"}
def textents(t):
    t=strip(t);out=[]
    for w in sorted(set(re.findall(r'[a-z]{4,}',t))&VOC): out.append(('TXT:'+w,{'t:'+w}|{'c:'+k for k,r in CRE.items() if r.search(w)}))
    return out
# finals
rxs=C.defaultdict(list)
for r in F['rx']: rxs[r['consult_uid']].append(r)
meds=C.defaultdict(list)
for m in F['med']: meds[m['rx']].append(m)
def merge(ents):
    out=[]
    for n,tg,x in ents:
        for o in out:
            if o[1]&tg: o[1]|=tg;o[3].append(n);break
        else: out.append([n,set(tg),x,[n]])
    return out
rows=[];pat=C.Counter();pat_drop=C.Counter();tot=C.Counter()
for stem,(cu,day) in sorted(M.items()):
    cand=rxs.get(cu,[])
    cand=sorted(cand,key=lambda r:(not r['is_draft'],r['updated_at'] or ''),reverse=True)
    rx=cand[0] if cand else None
    d=json.load(open(R+day+'/prescriptions/'+stem+'.prescription.json'))
    tr=json.load(open(R+day+'/'+stem+'.transcript.json'));ttxt=((tr.get('english') or '')+' '+(tr.get('transcript') or '')).lower()
    # draft
    D=[];ncl=0;st=C.Counter()
    for r in d.get('reviews',[]):
        if r['section']!='MEDICINE': continue
        st[r['status']]+=1;nm=r['extracted_name'];tg=tags(nm)
        if r['status']=='NEEDS_CONFIRMATION' and r['suggestions']:
            s=r['suggestions'][0]['medicine'];tg|=tags((s.get('brand_name') or '')+' '+(s.get('generic_name') or ''))
        D.append((nm,tg,'rev'))
    pom=' '.join(strip(x.get('management_plan','')) for x in d['prescription']['general_practitioner_prescription'].get('plan_of_management',[]))
    for n,tg in textents(pom): D.append((n,tg,'txt'))
    D=merge(D)
    Fi=[]
    if rx:
        for m in meds.get(rx['uid'],[]): Fi.append((m['brand_name'] or m['generic_name'],tags((m['brand_name'] or '')+' '+(m['generic_name'] or '')),'struct',m))
        fs=[('struct' ) for _ in Fi]
        pj=rx['pom'] or ''
        try: ptxt=' '.join(strip(x.get('management_plan','')) for x in json.loads(pj))
        except Exception: ptxt=strip(pj)
        for n,tg in textents(ptxt): Fi.append((n,tg,'txt',None))
    Fm=[]
    for n,tg,src,*mm in Fi:
        for o in Fm:
            if o[1]&tg: o[1]|=tg;o[3].append(src);o[4]=o[4] or (mm[0] if mm else None);break
        else: Fm.append([n,set(tg),src,[src],mm[0] if mm else None])
    used=set();both=0;chg=0;added=[];
    for fi,f in enumerate(Fm):
        hit=None
        for di,dd in enumerate(D):
            if di in used: continue
            # require concept or token overlap
            if f[1]&dd[1]: hit=di;break
        if hit is None: added.append(f);continue
        used.add(hit);both+=1
        dn=D[hit][0];nums=set(re.findall(r'\d+',dn));fm=f[4]
        if nums and fm:
            fn=set(re.findall(r'\d+',' '.join(str(fm.get(k) or '') for k in ('brand_name','generic_name','strength','dosage'))))
            if fn and not nums&fn: chg+=1
        pat[f[0].lower()[:30]]+=0
    dropped=[dd for i,dd in enumerate(D) if i not in used]
    for a in added: pat[('ADD',a[0].lower()[:30])]+=1
    for a in dropped: pat_drop[a[0].lower()[:30]]+=1
    # transcript
    spoken=0
    for a in added:
        keys=[t[2:] for t in a[1] if t.startswith('t:')]+[CONC[t[2:]] for t in a[1] if t.startswith('c:')]
        ok=any(k in ttxt for k in keys if not k.startswith('(') and '|' not in k and '\\' not in k) or any(re.search(k,ttxt) for k in keys if ('|' in k or '\\' in k))
        a.append(ok);spoken+=ok
    dcl=sum(1 for dd in D if dd[2]=='rev' and not (toks(dd[0])))  # no usable token
    rows.append(dict(consult_uid=cu,date=day,rx_uid=rx['uid'] if rx else '',is_draft=rx['is_draft'] if rx else '',n_final=len(Fm),n_final_struct=sum(1 for f in Fm if f[2]=='struct'),n_draft=len(D),n_draft_review=sum(1 for dd in D if dd[2]=='rev'),both=both,added=len(added),added_struct=sum(1 for a in added if a[2]=="struct"),dropped_rev=sum(1 for dd in dropped if dd[2]=="rev"),added_spoken=spoken,added_not_spoken=len(added)-spoken,dropped=len(dropped),changed=chg,rev_no_match=st['NO_MATCH'],rev_needs_conf=st['NEEDS_CONFIRMATION'],rev_accepted=sum(v for k,v in st.items() if k not in('NO_MATCH','NEEDS_CONFIRMATION'))))
H=list(rows[0]);open('per_consult.tsv','w').write('\t'.join(H)+'\n'+'\n'.join('\t'.join(str(r[h]) for h in H) for r in rows)+'\n')
os.chmod('per_consult.tsv',0o600)
S=lambda k:sum(r[k] for r in rows)
lk=[r for r in rows if r['rx_uid']]
print('consults',len(rows),'linked',len(lk),'final_rx',sum(1 for r in lk if r['is_draft'] is False),'rx_with_struct_meds',sum(1 for r in rows if r['n_final_struct']>0))
print('final>0',sum(1 for r in rows if r['n_final']>0),'draft>0',sum(1 for r in rows if r['n_draft']>0),'both>0',sum(1 for r in rows if r['n_final']>0 and r['n_draft']>0))
for k in ('n_final','n_final_struct','n_draft','n_draft_review','both','added','added_struct','dropped_rev','added_spoken','added_not_spoken','dropped','changed','rev_no_match','rev_needs_conf','rev_accepted'): print(k,S(k))
print('consults identical',sum(1 for r in rows if r['added']==0 and r['dropped']==0 and r['n_final']>0),'with any add',sum(1 for r in rows if r['added']>0),'with any drop',sum(1 for r in rows if r['dropped']>0))
print('TOP ADD',[(k[1],v) for k,v in pat.most_common(60) if isinstance(k,tuple)][:25])
print('TOP DROP',pat_drop.most_common(15))
