import json,collections
keys=collections.Counter(); st=collections.Counter(); n=0
for l in open("/home/eta/eta-data/consult/clips/index.jsonl"):
    try: d=json.loads(l)
    except: continue
    n+=1; keys.update(d.keys()); st[(d.get("status"),d.get("skip_reason"))]+=1
print(n); print(dict(keys)); print(st.most_common(20))
d=json.load(open("/home/eta/eta-data/consult/clip-index/presc-map.json"))
print(type(d),len(d))
it=list(d.items())[:2] if isinstance(d,dict) else d[:2]
print(str(it)[:700])
