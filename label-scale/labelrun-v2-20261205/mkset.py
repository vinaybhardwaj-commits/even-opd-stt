# usage: mkset.py K [SIZE]  -> items_oK.json from prepped items for plan ids [(K-1)*SIZE, K*SIZE); reports what is missing
import sys,os,json,glob
OUT=os.path.expanduser('~/oc/fable/labelrun-v2-20261205')
K=int(sys.argv[1]); SIZE=int(sys.argv[2]) if len(sys.argv)>2 else 400
plan=json.load(open(OUT+'/plan.json')); ids=[e['id'] for e in plan[(K-1)*SIZE:K*SIZE]]
have={}
for f in sorted(glob.glob(OUT+'/items_new_w*.jsonl')):
    for l in open(f):
        try: o=json.loads(l)
        except Exception: continue
        have[o['id']]=o
items=[have[i] for i in ids if i in have]
miss=[i for i in ids if i not in have]
json.dump(dict(set='o%d'%K,items=items),open(f'{OUT}/items_o{K}.json','w'))
print('set o%d'%K,'items',len(items),'missing',len(miss),miss[:10],'windows',sum(len(i['windows']) for i in items),'no-window',sum(1 for i in items if not i['windows']))
