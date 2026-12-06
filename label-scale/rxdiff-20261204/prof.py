import json,glob,collections as C
sec=C.Counter();st=C.Counter();mk=C.Counter();n=0;ids=set();med=0;ex=None
for f in glob.glob('*/prescriptions/*.prescription.json'):
    d=json.load(open(f));ids.add(f.split('/')[-1].split('_')[0])
    for r in d.get('reviews',[]):
        sec[r['section']]+=1;st[(r['section'],r['status'])]+=1
        if r['section'].upper().startswith('MED'):
            for s in r['suggestions'][:1]:
                mk.update(s.get('medicine',{}).keys())
                if ex is None: ex=(r['extracted_name'],s['display_name'],{k:(str(v)[:30]) for k,v in s['medicine'].items()})
print(len(ids));print(sec);print(st);print(mk);print(ex)
