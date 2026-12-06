# stage 3: review queue (batches of 30), audio embedded as data URIs. English rendering via Saaras translate mode on the snippet.
import json,os,random,base64,collections,sys,hashlib,string
from concurrent.futures import ThreadPoolExecutor
import jl,lexmod,jury
W=jl.W
BATCH=30
spans={json.loads(l)["span_id"]:json.loads(l) for l in open(W+"/spans.jsonl")}
J=[json.loads(l) for l in open(W+"/jury.jsonl")]
raw={}
for l in open(W+"/jury_raw.jsonl"):
    r=json.loads(l)
    if "tally" in r and r["span_id"] in spans: raw[r["span_id"]]=r
TR={"drug":0,"test":1,"proc":1,"dx":2}
alias=jury.alias
DENYQ=set("fights creamy mildly bulge medicated slipper hydrates chest shoulder methyl lactic venous daily heart human allergy alcohol sulfate action bloated bloating herbal inhalant epidermis galact griping oxalate follicles pelvis cardio control factor stomach calming sacral neuro renal silicone papaya stockings magnesia".split())
cands=[]
rnd=random.Random(20261205)
for j in J:
    s=spans[j["span_id"]]
    open_cl=[c for c in j["clusters"] if c["state"]=="open"]
    if j["status"]=="unresolved":
        show=[c for c in open_cl if c["type"]!="dx" and c["word"] not in DENYQ]
        if not show: continue   # diagnoses are left to the jury
        cands.append((j,s,show,False))
    else:
        if rnd.random()<0.10:
            show=[c for c in j["clusters"] if c["type"]!="dx"] or j["clusters"]
            cands.append((j,s,show,True))
def trank(show): return min(TR.get(c["type"],2) for c in show)
def hist_of(u):
    h=jury.HIST.get(u)
    if not h: return None
    cur=list(h.get("current_medications_120d",[]))
    rx=[]
    for m in sorted(h.get("prior_medications",[]),key=lambda m:m["date"],reverse=True)[:4]:
        for d in m.get("drugs",[]):
            if d not in rx and d not in cur: rx.append(d)
    dx=[]
    for m in sorted(h.get("prior_diagnoses",[]),key=lambda m:m["date"],reverse=True)[:8]:
        for d in m.get("dx",[]):
            if d not in dx: dx.append(d)
    return dict(current_drugs=cur[:12],recent_drugs=rx[:14],diagnoses=dx[:10],age=h.get("age_years"),sex=h.get("sex"))
def key(x):
    j,s,show,aud=x
    return (0 if aud is False else 1, 0 if s["heldout"] else 1, trank(show), 0 if any(c.get("in_history") for c in s["candidates"]) else 1, s["jury_order"])
main=sorted([x for x in cands if not x[3]],key=key)
aud=[x for x in cands if x[3]]
# interleave audit items uniformly (hidden) among the main queue
items_order=list(main)
for a in aud:
    items_order.insert(rnd.randrange(0,len(items_order)+1),a)
def translate(sid):
    p=f"{W}/audio/{sid}.mp3"
    cache=f"{W}/english_cache/{sid}.txt"
    if os.path.exists(cache): return open(cache).read()
    t=jury.sarvam_sync(open(p,"rb").read(),"translate")
    if t is None: t=""
    os.makedirs(W+"/english_cache",exist_ok=True); open(cache,"w").write(t)
    return t
def english_for(j,s,r):
    t=translate(j["span_id"])
    if t.strip(): return t.strip()
    v=s.get("versions") or {}
    return (v.get("saaras_en") or (r or {}).get("extra",{}).get("saaras_en") or "").strip()
def disp(w): return w.strip()
def build_item(x,pos):
    j,s,show,aud=x; r=raw[j["span_id"]]
    # voters: letters shuffled per item
    names=[n for n,v in r["voters"].items() if "votes" in v]
    rr=random.Random(j["span_id"]); rr.shuffle(names)
    voters=[]
    shown_words=[]
    for i,n in enumerate(names):
        v=r["voters"][n]; ws=[]
        for c,vote in zip(s["candidates"],v["votes"]):
            if c["type"]=="dx": continue
            if vote=="yes": ws.append(disp(c["word"]))
            elif vote=="unsure": ws.append(disp(c["word"])+" (unsure)")
        for h in v.get("heard",[]):
            h=h.strip()
            if not h or any(lexmod.norm(h)==lexmod.norm(w.replace(" (unsure)","")) or jury.same(h,w.replace(" (unsure)","")) for w in ws): continue
            m=lexmod.match(lexmod.norm(h).split()[0],jury.L,jury.words) if lexmod.norm(h) else None
            if m or any(jury.same(h,x2) for c in s["candidates"] for x2 in jury.variants(c)): ws.append(h)
        ws=ws[:5]
        voters.append(dict(letter=string.ascii_uppercase[i],words=ws,decoy_flag=bool(v.get("decoy_hit"))))
        shown_words+=ws
    # choices: open clusters' words (deduped) + extra words heard by >=2 voters
    choices=[]
    def addc(w):
        w=w.replace(" (unsure)","").strip()
        if w and not any(jury.same(w,c) for c in choices): choices.append(w)
    for c in show: addc(c["word"])
    cnt=collections.Counter()
    for v in voters:
        for w in set(x.replace(" (unsure)","") for x in v["words"]): cnt[w.lower()]+=1
    for w,n in cnt.most_common():
        if n>=2 and len(choices)<8: addc(w)
    hist=hist_of(s["consult_uid"])
    mp3=open(f"{W}/audio/{s['span_id']}.mp3","rb").read()
    return dict(item_id=s["span_id"],pos=pos,audio="data:audio/mpeg;base64,"+base64.b64encode(mp3).decode(),
        english=english_for(j,s,r),voters=voters,choices=choices,
        history=hist,history_note=None if hist else "No pre-consult history linked for this consult.",
        meta=dict(audit=aud,heldout=s["heldout"],kind=s["kind"],consult_uid=s["consult_uid"],t0=s["t0"],t1=s["t1"],
                  open_words=[c["word"] for c in show],jury_status=j["status"]))
os.makedirs(W+"/queue",exist_ok=True)
# english in parallel first
with ThreadPoolExecutor(6) as ex: list(ex.map(lambda x:translate(x[0]["span_id"]),items_order))
batches=[items_order[i:i+BATCH] for i in range(0,len(items_order),BATCH)]
man=[]
for bi,b in enumerate(batches,1):
    items=[build_item(x,(bi-1)*BATCH+k+1) for k,x in enumerate(b)]
    fn=f"batch_{bi:03d}.json"
    json.dump(dict(batch=bi,items=items),open(W+"/queue/"+fn,"w"),ensure_ascii=False)
    man.append(dict(batch=bi,file=fn,n=len(items),heldout=sum(i["meta"]["heldout"] for i in items),audit=sum(i["meta"]["audit"] for i in items)))
json.dump(dict(batches=man),open(W+"/queue/manifest.json","w"),indent=1)
# internal queue summary (no audio)
summ=[dict(item_id=i["item_id"],**i["meta"]) for fn in sorted(os.listdir(W+"/queue")) if fn.startswith("batch_") for i in json.load(open(W+"/queue/"+fn))["items"]]
json.dump(dict(queue=summ),open(W+"/review_queue.json","w"),ensure_ascii=False,indent=0)
print("queue items",len(items_order),"main",len(main),"audit",len(aud),"batches",len(batches),"heldout",sum(1 for x in items_order if x[1]["heldout"]),"spent",round(jl.spent_inr(),1))
