import json,os,hashlib,collections
W=os.path.expanduser("~/oc/fable/jury-20261205")
def load(p): return [json.loads(l) for l in open(p)] if os.path.exists(p) else []
A=load(W+"/spans_a.jsonl"); B0=load(W+"/spans_b.jsonl")
DENY2=set("hinged checkup coronary gastritis ointmant cervical ulcer bandage vaginal irritation analysis abdomen spine rheumatoid typhoid gargle steroid vitamins sugar fasting".split())
B=[]
for s in B0:
    s["candidates"]=[c for c in s["candidates"] if c["word"] not in DENY2]
    if s["candidates"]: B.append(s)
TR={"drug":0,"test":1,"proc":1,"dx":2}
def trank(s): return min(TR.get(c["type"],2) for c in s["candidates"])
def key(s):
    h=int(hashlib.sha1(s["span_id"].encode()).hexdigest()[:8],16)
    return (0 if s["heldout"] else 1, trank(s), 0 if any(c.get("in_history") for c in s["candidates"]) else 1, 0 if s["kind"]=="label" else 1, h)
allsp=sorted(A+B,key=key)
for i,s in enumerate(allsp): s["rank"]=i
ho=[s for s in allsp if s["heldout"]]; tr=[s for s in allsp if not s["heldout"]]
# jury order: held-out head, then training label spans (drug/test first), then remaining held-out
HEAD=int(os.environ.get("HEAD","1300"))
dtr=[s for s in tr if trank(s)<2]; dxtr=[s for s in tr if trank(s)>=2]
order=ho[:HEAD]+dtr+ho[HEAD:]+dxtr
for i,s in enumerate(order): s["jury_order"]=i
with open(W+"/spans.jsonl","w") as f:
    for s in order: f.write(json.dumps(s,ensure_ascii=False)+"\n")
print("spans",len(order),"heldout",len(ho),"train",len(tr),"by kind",collections.Counter((s["kind"],s["heldout"]) for s in order),"drug-first",collections.Counter(trank(s) for s in order))
