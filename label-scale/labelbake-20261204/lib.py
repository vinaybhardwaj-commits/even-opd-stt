import os,re,json,html,sys,random
BASE=os.path.expanduser('~/oc/fable/labelbake-20261204')
sys.path.insert(0,BASE+'/pylib')
from rapidfuzz import fuzz
R=os.path.expanduser('~/eta-data/prod-scribe-clips/vZmEPseTKP3vS3DrZzrv/')
RX=os.path.expanduser('~/oc/fable/rxdiff-20261204')
FORMWORDS=set('tab tabs tablet tablets cap caps capsule capsules syp syrup inj injection cream gel oint ointment drops drop spray sachet powder sr xr er forte plus oral solution suspension lotion roll chewable oil nasal eye ear duo dt md ds mr cr'.split())
CLASSWORDS=set('painkiller pain relief muscle relaxant local application bp diabetes sugar tablet medicine medicines supplement supplements antibiotic vitamin vitamins cream gel ointment name stated unclear tab cap with and for'.split())
BADWORDS={'stated','unclear'}

def strip_html(t): return html.unescape(re.sub(r'<[^>]+>',' ',t or '')).replace('\xa0',' ')
def norm(s): return re.sub(r'\s+',' ',re.sub(r'[^a-z0-9 +]',' ',(s or '').lower())).strip()
def clean_drug(s):
    s=(s or '').lower()
    s=re.sub(r'\(.*?\)',' ',s)
    s=re.sub(r'\b\d+(?:\.\d+)?\s*(?:mg|mcg|gm|g|ml|iu|%|units?|mu|ug)\b',' ',s)
    s=re.sub(r'[^a-z0-9\s\-]',' ',s)
    ws=[w for w in s.split() if w not in FORMWORDS and not re.fullmatch(r'[\d\-]+',w)]
    return ' '.join(ws)
def components(s): return [c for c in (clean_drug(x) for x in re.split(r'\s*[+/]\s*',s or '')) if c]
def fuzzy_in(text,aliases,thr=85):
    for a in aliases:
        if len(a)>=4:
            if fuzz.partial_ratio(a,text)>=thr: return True
        elif a and re.search(r'\b'+re.escape(a)+r'\b',text): return True
    return False
def drug_entry(brand,generic,extra_alias=()):
    cb=components(brand); cg=components(generic)
    disp=' + '.join(cb) if cb else ' + '.join(cg)
    words=set(disp.split())
    if not disp or (words<=CLASSWORDS) or (words&BADWORDS) or len(disp)<3: return None
    al=set(cb+cg)|{x for x in extra_alias if x}
    for a in list(al):
        for w in a.split():
            if len(w)>=5 and w not in CLASSWORDS: al.add(w)
    return dict(term=disp.title(),type='drug',aliases=sorted(al))
def simple_entry(name,typ):
    n=re.sub(r'\s+',' ',strip_html(name)).strip().lstrip('?').strip()
    if len(n)<3 or len(n)>70: return None
    return dict(term=n,type=typ,aliases=[n.lower()])
def load_ns():
    cwd=os.getcwd(); os.chdir(RX)
    try:
        src=open(RX+'/analyse.py').read().split('# finals')[0]
        ns={'__name__':'ax'}; exec(compile(src,'analyse_head','exec'),ns)
    finally: os.chdir(cwd)
    return ns
def toksets(e):
    ns=load_ns.STOP if hasattr(load_ns,'STOP') else set()
    return {w for a in e['aliases'] for w in re.findall(r'[a-z]{5,}',a) if w not in CLASSWORDS and w not in FORMWORDS}
def merge_into(lst,e,signed,src):
    for o in lst:
        if o['type']!=e['type']: continue
        same=norm(o['term'])==norm(e['term'])
        if not same and e['type']=='drug':
            same=bool(toksets(o)&toksets(e)) or fuzz.ratio(norm(o['term']),norm(e['term']))>=92
        if same:
            o['aliases']=sorted(set(o['aliases'])|set(e['aliases'])); o['signed']=o['signed'] or signed; o['sources'].add(src); return
    e=dict(e); e['signed']=signed; e['sources']={src}; lst.append(e)
def build_all():
    ns=load_ns(); F=ns['F']; M=ns['M']; textents=ns['textents']
    rxs={}
    for r in F['rx']: rxs.setdefault(r['consult_uid'],[]).append(r)
    meds={}
    for m in F['med']: meds.setdefault(m['rx'],[]).append(m)
    out={}
    for stem,(cu,day) in sorted(M.items()):
        cand=sorted(rxs.get(cu,[]),key=lambda r:(not r['is_draft'],r['updated_at'] or ''),reverse=True)
        rx=cand[0] if cand else None
        d=json.load(open(R+day+'/prescriptions/'+stem+'.prescription.json'))
        tr=json.load(open(R+day+'/'+stem+'.transcript.json'))
        lst=[]
        # signed drugs
        if rx:
            for m in meds.get(rx['uid'],[]):
                e=drug_entry(m['brand_name'],m['generic_name'])
                if e: merge_into(lst,e,True,'signed_struct')
            try: ptxt=' '.join(strip_html(x.get('management_plan','')) for x in json.loads(rx['pom'] or '[]'))
            except Exception: ptxt=strip_html(rx['pom'] or '')
            for n,_ in textents(ptxt.lower()):
                w=n[4:]; merge_into(lst,dict(term=w.capitalize(),type='drug',aliases=[w]),True,'signed_text')
        nsigned=sum(1 for o in lst if o['signed'])
        P=d['prescription']; G=P['general_practitioner_prescription']
        # draft drugs
        for m in P.get('medications',[]) or []:
            e=drug_entry(m.get('brand_name'),m.get('generic_name'))
            if e: merge_into(lst,e,False,'draft_med')
        for r in d.get('reviews',[]):
            if r['section']=='MEDICINE':
                ex=[]
                if r.get('suggestions'):
                    s=r['suggestions'][0].get('medicine',{}) if r['status']=='NEEDS_CONFIRMATION' else {}
                    ex=components(s.get('brand_name'))+components(s.get('generic_name'))
                e=drug_entry(r['extracted_name'],'',ex)
                if e: merge_into(lst,e,False,'draft_review')
        dptxt=' '.join(strip_html(x.get('management_plan','')) for x in G.get('plan_of_management',[]))
        for n,_ in textents(dptxt.lower()):
            w=n[4:]; merge_into(lst,dict(term=w.capitalize(),type='drug',aliases=[w]),False,'draft_text')
        # dx / tests / procs
        for pc in G.get('presenting_complaints',[]):
            for dx in pc.get('diagnoses',[]):
                e=simple_entry(dx.get('diagnosis_or_impression',''),'dx')
                if e: merge_into(lst,e,False,'draft_dx')
        for c in P.get('comorbidities',[]) or []:
            e=simple_entry((c.get('comorbidity') or {}).get('name',''),'dx')
            if e: merge_into(lst,e,False,'draft_comorb')
        for fi in P.get('further_investigation',[]) or []:
            e=simple_entry((fi.get('investigation') or {}).get('name',''),'test')
            if e: merge_into(lst,e,False,'draft_test')
        for pm in G.get('plan_of_management',[]):
            for sp in pm.get('surgery_or_procedure_recommendation',[]) or []:
                e=simple_entry((sp.get('surgery_or_procedure') or {}).get('name',''),'proc')
                if e: merge_into(lst,e,False,'draft_proc')
        for r in d.get('reviews',[]):
            t={'DIAGNOSIS':'dx','COMORBIDITY':'dx','INVESTIGATION':'test','SURGERY':'proc'}.get(r['section'])
            if t:
                e=simple_entry(r['extracted_name'],t)
                if e: merge_into(lst,e,False,'draft_review')
        # priority order and cap
        pri={'drug':0,'dx':1,'test':2,'proc':3}
        lst.sort(key=lambda o:(not o['signed'],pri[o['type']],o['term']))
        lst=lst[:40]
        for o in lst: o['sources']=sorted(o['sources'])
        ttxt=' '.join([tr.get('english') or '',tr.get('transcript') or '']+[e.get('text','') for e in tr.get('entries',[])]+[e.get('text','') for e in tr.get('english_entries',[])]).lower()
        out[cu]=dict(consult_uid=cu,stem=stem,day=day,terms=lst,n_signed=nsigned,ttxt=ttxt,tr_dur=tr.get('duration_s'),rx_uid=rx['uid'] if rx else None)
    return out
