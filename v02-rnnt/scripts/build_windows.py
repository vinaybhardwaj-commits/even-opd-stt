"""v2 step 1: windows to rewrite with Neon. Only index consults (train+dev; held-out patients/uids asserted absent), only Saaras segments in kn/hi/te (after script retag).
Events: (a) every Neon 'yes' of a non-decoy labelrun-v2 row, (b) every jury-settled spoken term, (c) every Saaras segment holding a clinical token (lexicon or this consult's candidate terms).
Each event -> the Saaras segments overlapping +-6 s, snapped OUTWARD to segment boundaries, extended to >=10 s; overlapping windows merged (<=30 s), else the later one starts after the earlier.
Output data/windows.jsonl (+ data/windows_hints.json)."""
import os,sys,json,re,random,collections
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from common import *
from seglib import load_segments
LAB2=LAB+"labels.jsonl"; JURY=os.path.expanduser("~/oc/fable/jury-20261205/jury.jsonl")
held_p=heldout_patients(); held_u=heldout_uids()
idx=[json.loads(l) for l in open(W+"data/index.jsonl")]
for i in idx: assert i["consult_uid"] not in held_u and i["patient_key"] not in held_p and i["split"] in ("train","dev"),"HELD-OUT/test leak "+i["consult_uid"]
byu={i["consult_uid"]:i for i in idx}
labels=collections.defaultdict(list); decoy_pool=[]
for l in open(LAB2):
    r=json.loads(l)
    if r["role"]=="decoy": decoy_pool.append(r)
    if r["consult_uid"] in byu: labels[r["consult_uid"]].append(r)
jury=collections.defaultdict(list)
for l in open(JURY):
    j=json.loads(l)
    if j.get("heldout") or j["consult_uid"] not in byu: continue
    jury[j["consult_uid"]].append(j)
VD=os.path.expanduser("~/oc/fable/jury-20261205/")
SPANS={}
for f_ in ("spans.jsonl","spans_a.jsonl","spans_b.jsonl"):
    for l in open(VD+f_): s_=json.loads(l); SPANS[s_["span_id"]]=s_
import glob
verd=collections.defaultdict(list); rep0=collections.Counter()
for f_ in sorted(glob.glob(VD+"verdicts/batch_*.json")):
    for v in json.load(open(f_)):
        sp=SPANS.get(v["item_id"])
        if not sp: rep0["verdict_no_span"]+=1; continue
        if sp["heldout"] or sp["consult_uid"] not in byu: rep0["verdict_heldout_or_not_in_index_ignored"]+=1; continue
        verd[sp["consult_uid"]].append((sp,v)); rep0["verdict_used"]+=1
OLDH=json.load(open(W+"data/windows_hints_v2.json"))
cache={}
for l in open(W+"data/xlit_cache.jsonl"): r=json.loads(l); cache[(r["w"],r["lang"])]=r["out"]
LX=json.load(open(W+"data/lexicon_v1.json"))["global"]
CLW=set(w for w,c in LX["generic"])|set(w for w,c in LX["inv"])|set(w for w,c in sorted(LX["brand"],key=lambda x:-x[1])[:700])|set(w for w,c in LX["dx"] if len(w)>=6)
CLW={w for w in CLW if len(w)>=4}
NATIVE={l:{cache[(w,l)]:w for w in CLW if cache.get((w,l))} for l in ("kn","hi","te")}
from indic_text import WORD      # v0.2: marks (vowel signs, viramas) are word characters; the old [^\W\d_]+ cut native words at every matra
def cand_words(rows):
    s=set()
    for r in rows:
        if r["role"]=="decoy": continue
        for t in [r["term"]]+list(r.get("aliases") or [])+[r.get("target_text") or ""]:
            for w in re.findall(r"[A-Za-z]+",t or ""):
                if len(w)>=4: s.add(w.lower())
    return s
def seg_has_clin(text,lang,cw):
    for w in WORD.findall(text):
        wl=w.lower()
        if wl in CLW or wl in cw: return wl
        n=NATIVE[lang].get(w)
        if n: return n
        for c in cw:
            if cache.get((c,lang))==w: return c
    return None
out=[]; rep=collections.Counter(rep0); hints={}
rng=random.Random(20261205)
for i in idx:
    uid=i["consult_uid"]; segs=load_segments(i["saaras"],retag=True)
    ok=[k for k,s in enumerate(segs) if s["lang"] in LANGS]
    if not ok: rep["consult_no_indic_segments"]+=1; continue
    cw=cand_words(labels[uid]); ev=[]            # (k0,k1,kind,term) segment index ranges
    def seg_range(a,b):
        ks=[k for k,s in enumerate(segs) if s["t1"]>a and s["t0"]<b and s["lang"] in LANGS]
        return (ks[0],ks[-1]) if ks else None
    for r in labels[uid]:
        if r["role"]=="decoy" or r.get("neon_spoken")!="yes": continue
        t=r.get("neon_t_sec") if r.get("neon_t_sec") is not None else r.get("t_sec")
        if t is None: continue
        sr=seg_range(t-6,t+6)
        if sr: ev.append((sr[0],sr[1],"neon_yes",r["term"]))
        else: rep["event_neon_yes_not_in_indic_segments"]+=1
    for j in jury[uid]:
        if j["status"]!="settled": continue
        for c in j["clusters"]:
            if c["state"]=="yes":
                sr=seg_range(j["t0"]-1,j["t1"]+1)
                if sr: ev.append((sr[0],sr[1],"jury_yes",c["word"]))
    for sp,v in verd[uid]:
        sr=seg_range(sp["t0"]-1,sp["t1"]+1)
        if sr: ev.append((sr[0],sr[1],"verdict",";".join(v.get("picks") or [])))
    for k in ok:
        h=seg_has_clin(segs[k]["text"],segs[k]["lang"],cw)
        if h: ev.append((k,k,"clin_token",h))
    rep["events_neon_yes"]+=sum(e[2]=="neon_yes" for e in ev); rep["events_jury_yes"]+=sum(e[2]=="jury_yes" for e in ev); rep["events_clin_token"]+=sum(e[2]=="clin_token" for e in ev)
    # snap: each event -> segment range, merge, extend to >=10 s
    ev.sort(); rngs=[]
    for k0,k1,kind,term in ev:
        if rngs and k0<=rngs[-1]["k1"]+0 and (segs[max(k1,rngs[-1]["k1"])]["t1"]-segs[rngs[-1]["k0"]]["t0"])<=30:
            rngs[-1]["k1"]=max(rngs[-1]["k1"],k1); rngs[-1]["kinds"].add(kind); rngs[-1]["terms"].append(term)
        else:
            k0n=max(k0,rngs[-1]["k1"]+1) if rngs and k0<=rngs[-1]["k1"] else k0
            rngs.append({"k0":k0n,"k1":max(k0n,k1),"kinds":{kind},"terms":[term]})
    last_end=-1
    for r_ in rngs:
        k0,k1=r_["k0"],r_["k1"]
        def contiguous(a,b): return all(segs[x]["lang"] in LANGS for x in range(a,b+1))
        while segs[k1]["t1"]-segs[k0]["t0"]<10:
            grew=False
            if k1+1<len(segs) and segs[k1+1]["lang"] in LANGS and segs[k1+1]["t0"]-segs[k1]["t1"]<=1.5: k1+=1; grew=True
            if segs[k1]["t1"]-segs[k0]["t0"]<10 and k0-1>last_end and k0-1>=0 and segs[k0-1]["lang"] in LANGS and segs[k0]["t0"]-segs[k0-1]["t1"]<=1.5: k0-=1; grew=True
            if not grew: break
        if k0<=last_end: k0=last_end+1
        if k0>k1 or not contiguous(k0,k1): rep["window_dropped_noncontiguous"]+=1; continue
        cen=sum(i_ for i_ in range(k0,k1+1))/(k1-k0+1)
        while segs[k1]["t1"]-segs[k0]["t0"]>20 and k1>k0:        # <=20 s: trim the end farther from the event
            if abs(k1-cen)>=abs(k0-cen): k1-=1
            else: k0+=1
        dur=segs[k1]["t1"]-segs[k0]["t0"]
        if dur>20: rep["window_dropped_over20"]+=1; continue
        if dur<4: rep["window_dropped_short"]+=1; continue
        last_end=k1
        w={"wid":"%s_x%02d"%(uid,sum(1 for o_ in out if o_["uid"]==uid)),"uid":uid,"split":i["split"],"patient_key":i["patient_key"],"t0":round(segs[k0]["t0"],2),"t1":round(segs[k1]["t1"],2),"dur":round(dur,2),"k0":k0,"k1":k1,"kinds":sorted(r_["kinds"]),"event_terms":r_["terms"][:12],"lang":collections.Counter(segs[k]["lang"] for k in range(k0,k1+1)).most_common(1)[0][0],"saaras_text":" ".join(segs[k]["text"] for k in range(k0,k1+1))}
        out.append(w)
    # hints: this consult's signed/draft terms (prescription drugs, tests, history), canary decoys: 5 of OTHER patients
    terms=[]; seen=set()
    for r in labels[uid]:
        if r["role"]=="decoy": continue
        t=r["term"].strip()
        if t.lower() not in seen: seen.add(t.lower()); terms.append(t)
    own={w for t in terms for w in re.findall(r"[a-z]+",t.lower())}
    pool=[r for r in decoy_pool if r["consult_uid"]!=uid and r["patient_key"]!=i["patient_key"] and r["type"] in ("drug","test") and r["train_use"]=="negative" and not (set(re.findall(r"[a-z]+",r["term"].lower()))&own)]
    can=[]
    rng=random.Random("20261205-"+uid)      # v0.2: per-consult seed (a shared sequential rng would change every old consult's canaries when consults are added)
    for r in rng.sample(pool,min(len(pool),40)):
        if r["term"].lower() not in {c.lower() for c in can} and r["term"].lower() not in seen: can.append(r["term"])
        if len(can)==5: break
    hints[uid]=OLDH[uid] if uid in OLDH else {"terms":terms[:90],"canaries":can}      # old consults keep the exact term/canary lists their Neon prompts were built with
assert not any(w["patient_key"] in held_p or w["uid"] in held_u for w in out)
with open(W+"data/windows.jsonl","w") as f:
    for w in out: f.write(json.dumps(w,ensure_ascii=False)+"\n")
json.dump(hints,open(W+"data/windows_hints.json","w"),ensure_ascii=False)
rep["windows"]=len(out); rep["window_hours"]=round(sum(w["dur"] for w in out)/3600,2); rep["consults_with_windows"]=len({w["uid"] for w in out})
rep["by_kind"]=dict(collections.Counter(k for w in out for k in w["kinds"]))
rep["dur_pcts_10_50_90_max"]=[round(x,1) for x in __import__("numpy").percentile([w["dur"] for w in out],[10,50,90,100])]
print(json.dumps(dict(rep),indent=1))
