import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from lib import *
import random
m=sys.argv[1]; model=MODELS[m]
E=os.path.expanduser('~/oc/fable/sttft-v2-20261205/evalrun/')
sys.path.insert(0,E)
try:
    import norm_ev as N; TESTS=[t for t in N.TEST_NAMES if t!='other test']; PROCS=[t for t in N.PROC_NAMES if t!='other surgery']
except Exception as e: TESTS=PROCS=['(unavailable)']
rows=[json.loads(l) for l in open(E+'outcomes.jsonl')]
sample_truth=json.dumps({'consult_uid':rows[0]['consult_uid'],'T0':rows[0]['T0']})
import collections
ref=collections.Counter(x for r in rows for x in r['T0']['referral']); dr=collections.Counter(x for r in rows for x in r['T0']['drug'])
fs=sorted(os.listdir(E+'outputs/mini_ctc_base/run1'))
d=json.load(open(E+'outputs/mini_ctc_base/run1/'+fs[0]))
pp=d['parsed']['predicted_plan']; trim={k:(v[:2] if isinstance(v,list) else v) for k,v in pp.items()}
sample_out=json.dumps({'consult_uid':d['consult_uid'],'engine':d['engine'],'run':d['run'],'ok':d['ok'],'parsed':{'predicted_plan':trim}})
names=[]
for f in fs[:60]:
    try:
        for it in json.load(open(E+'outputs/mini_ctc_base/run1/'+f))['parsed']['predicted_plan'].get('drugs',[])[:3]: names.append(it.get('name'))
    except Exception: pass
SPEC=f"""Write ONE self-contained Python 3 script (standard library only, no numpy/pandas) that scores plan-recovery ("T0") of four speech-engine variants against a reference. You have not seen any existing scorer; build it from this specification. The script must print, as its LAST stdout line, a single JSON object: {{"n_consults":N,"engines":{{"<engine>":{{"drug":f,"test":f,"procedure":f,"referral":f,"admission":f,"headline":f}}, ...}}}} with 4-decimal floats. Read files only; write nothing.

DATA (absolute paths)
1. PREDICTIONS: {E}outputs/<engine>/run<k>/<consult_uid>.json for k in 1,2,3. Engines: saaras_fill, mini, mini_ctc_base, ft_v2_nohint. Each file is one JSON object. If "ok" is false the run failed and is ignored. If true, d["parsed"]["predicted_plan"] holds the prediction. Sample (lists truncated to 2 items):
{sample_out}
Fields used: predicted_plan.drugs, .tests, .procedures, .referrals = lists of {{"name":str,"probability":number}}; predicted_plan.admission_advised = {{"probability":number, ...}}. Treat missing/non-dict items, empty names, or non-numeric probability as probability 0 (clamp probability to [0,1]); skip items with empty name.
2. REFERENCE: {E}outcomes.jsonl, one JSON object per line, keyed by "consult_uid"; use only row["T0"]. Sample:
{sample_truth}
T0.drug / test / procedure / referral are lists of canonical lowercase strings; T0.admission is a bool. Ignore T0 entries equal to "other test" or "other surgery".
3. {E}heldout_full.json is a JSON list of 600 consult metadata dicts (key consult_uid); not needed for scoring beyond optionally listing uids.

CANONICAL VOCABULARY. Reference tests come from this fixed list: {json.dumps(TESTS)}. Reference procedures come from this fixed list: {json.dumps(PROCS)}. Reference referral values are lowercase specialty names; the 40 most frequent are: {json.dumps([k for k,_ in ref.most_common(40)])}. Reference drugs are lowercase generic ingredient names; the 60 most frequent are {json.dumps([k for k,_ in dr.most_common(60)])}. Predictions are FREE TEXT names (e.g. brand names, strengths, dose forms, combinations); example predicted drug names: {json.dumps(names[:40])}. You must write your own normaliser that maps each predicted name into the canonical space: drugs -> lowercase generic ingredient(s) (a combination product yields several keys; strip dose forms like tab/cap/syp/inj/drops, strengths, frequencies); tests -> a canonical test name if the free text clearly denotes it (keyword/substring matching) else dropped; procedures -> canonical procedure class if clearly denoted else dropped; referrals -> lowercase specialty (map common variants, e.g. 'cardiologist' -> 'cardiology'; infer from the reference vocabulary above). Document your heuristics in comments.

SCORING DEFINITION
- Per consult, per engine, per run: build a dict key -> probability for each category (if several predicted names map to the same key keep the maximum probability). For admission the single value is admission_advised.probability.
- Majority vote over runs: n = number of runs with ok=true for that consult/engine. A key is predicted iff strictly more than half of those n runs (count*2 > n) contain the key with probability >= 0.30. Admission predicted iff count of runs with admission probability >= 0.30 satisfies count*2 > n. If n = 0 the prediction is empty.
- Micro-F1 per category over all scored consults: sum tp, fp, fn over consults (tp=|truth ∩ pred|, fp=|pred - truth|, fn=|truth - pred|), F1 = 2tp/(2tp+fp+fn) (0 if denominator 0). For admission truth set is {{"adm"}} if T0.admission else empty; prediction set {{"adm"}} if predicted.
- headline = mean of the four micro-F1 values drug, test, procedure, referral (admission excluded).
- Consults to score: the consults for which a prediction file exists for EACH of the engines mini, mini_ctc_base and ft_v2_nohint (expect 572) AND that appear in outcomes.jsonl. Use the same consult set for all four engines.
Return only the Python script in a single ```python fenced block."""
open(W+f'/partA_{m}_spec.txt','w').write(SPEC)
CLAUDE={'saaras_fill':0.449,'mini':0.396,'mini_ctc_base':0.398,'ft_v2_nohint':0.436}
prompt=SPEC; res=None; log=[]
for k in range(1,5):
    status(f'partA {m} iter {k} calling'); txt=call(model,[{'text':prompt}],tag=f'A_{m}')
    open(W+f'/partA_{m}_v{k}.raw.txt','w').write(txt)
    mm=re.findall(r'```(?:python)?\n(.*?)```',txt,re.S)
    code=max(mm,key=len) if mm else txt
    pf=W+f'/partA_{m}_v{k}.py'; open(pf,'w').write(code)
    p=subprocess.run(['nice','-n','10','python3','-I','-B',pf],capture_output=True,text=True,timeout=1800)
    ok=False
    if p.returncode==0:
        try: res=json.loads([l for l in p.stdout.strip().split('\n') if l.strip()][-1]); ok=True
        except Exception as e: err='last stdout line not JSON: '+repr(e)+'\n'+p.stdout[-500:]
    else: err=p.stderr[-2500:]
    log.append((k,ok,'' if ok else err[:300]))
    if ok: break
    prompt=SPEC+'\n\nYour previous script failed when run:\n'+err+'\n\nPrevious script:\n```python\n'+code+'\n```\nReturn the corrected complete script in one ```python block.'
json.dump(dict(model=model,result=res,iters=log,final_script=pf),open(W+f'/partA_{m}.json','w'),indent=1)
L=[f'# Part A ({model}): independent re-implementation of T0 scoring\n',f'Spec given to Gemini: partA_{m}_spec.txt. Gemini code saved verbatim: {os.path.basename(pf)} (raw replies partA_{m}_v*.raw.txt). Iterations: {len(log)} (failures fed back as tracebacks only).\n']
if res:
    L+=[f'Consults scored: {res.get("n_consults")}\n','| engine | drug | test | procedure | referral | admission | headline (Gemini) | headline (Claude) | delta |','|---|---|---|---|---|---|---|---|---|']
    for e,v in res['engines'].items():
        c=CLAUDE.get(e); L.append('| %s | %s | %s | %s | %s | %s | %s | %s | %s |'%(e,v.get('drug'),v.get('test'),v.get('procedure'),v.get('referral'),v.get('admission'),v.get('headline'),c,'' if c is None else '%+.3f'%(v['headline']-c)))
else: L.append('FAILED: '+json.dumps(log))
open(W+f'/partA_{m}.md','w').write('\n'.join(L)+'\n'); status(f'partA {m} done ok={bool(res)}')
