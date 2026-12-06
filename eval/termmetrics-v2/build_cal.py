import sys,os,json,random,collections,csv; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from tm2 import *
held={r["consult_uid"] for r in tsv(NV2+"heldout600.tsv")}
idx=[json.loads(l) for l in open(SW+"data/index.jsonl")]
tr={r["consult_uid"]:r for r in idx if r["split"]=="train" and r["consult_uid"] not in held}
rows=[json.loads(l) for l in open(FABLE+"labelrun-v2-20261205/labels.jsonl")]
rows=[r for r in rows if r["consult_uid"] in tr and r.get("complete") and not r.get("canary_hit")]
WD={}
def words(u):
    if u not in WD: WD[u]=Words(hyp_words(saaras_segs(tr[u]["saaras"])))
    return WD[u]
rng=random.Random(20261206)
pos=[r for r in rows if r["train_use"]=="positive" and r["t_sec"] is not None]
neg=[r for r in rows if r["train_use"] in("negative","negative_confirmed")]
negL=[r for r in neg if len("".join(ph(roman(x.lower())) for x in toks(r["term"])))>=5]
items=[]
def mk(kind,r,lo,hi):
    V=variants(r); wd=words(r["consult_uid"])
    it={"id":"c%03d"%len(items),"kind":kind,"uid":r["consult_uid"],"term":r["term"],"type":r["type"],"heard_as":r.get("heard_as") or "","aliases":r.get("aliases") or [],"lo":lo,"hi":hi,"variants":V,"sv":score_variants(V,wd,lo,hi),"cands":loose_cands(V,wd,lo,hi)}
    items.append(it)
for r in pos: mk("pos",r,r["t_sec"]-20,r["t_sec"]+20)
# negative terms vs a +-20 s window: centred on a positive of the same consult when there is one, else at a random point of the consult
byu=collections.defaultdict(list)
for r in pos: byu[r["consult_uid"]].append(r["t_sec"])
for r in rng.sample(negL,min(130,len(negL))):
    wd=words(r["consult_uid"]); u=r["consult_uid"]
    c=rng.choice(byu[u]) if byu.get(u) else rng.uniform(wd.t[0],wd.t[-1])
    mk("negwin",r,c-20,c+20)
# whole-transcript negatives (the real false-insertion setting)
for r in rng.sample(negL,100): mk("negfull",r,None,None)
for it in items:
    it["T"]=None
json.dump(items,open("cal_items.json","w"),ensure_ascii=False)
c=collections.Counter(); 
for it in items: c[(it["kind"],bool(it["cands"]))]+=1
print(len(items),dict(c))
