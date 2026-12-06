"""v2 step 3: decide, per window, what replaces the Saaras text. usage: merge_windows.py [words]   ('words' only writes data/mw_words.txt = Latin words of Neon outputs to transliterate)
Rules (fixed design): canary decoy in Neon's text -> DISCARD (keep Saaras). Non-clinical char-edit ratio Neon vs Saaras > 0.6 -> keep Saaras words, splice only Neon's clinical (Latin) tokens. Else the window's segments are replaced by Neon's text.
The prescription is a hint only: nothing is inserted unless Neon wrote it. V's verdicts (training spans only) are applied last and win."""
import os,sys,json,re,collections,glob,random
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from common import *
from seglib import load_segments
from indic_text import strip_punct
from rapidfuzz import fuzz
from rapidfuzz.distance import Levenshtein
held_p=heldout_patients(); held_u=heldout_uids()
ws=[json.loads(l) for l in open(W+"data/windows.jsonl")]; H=json.load(open(W+"data/windows_hints.json"))
raw={}
if os.path.exists(W+"data/neon_raw.jsonl"):
    for l in open(W+"data/neon_raw.jsonl"):
        o=json.loads(l)
        if o["ok"] or o["wid"] not in raw: raw[o["wid"]]=o
LAT=re.compile(r"[A-Za-z]+")
if len(sys.argv)>1 and sys.argv[1]=="words":
    S=set()
    for o in raw.values():
        if o["ok"] and o["text"]: S|={w.lower() for w in LAT.findall(o["text"]) if len(w)>=3}
    open(W+"data/mw_words.txt","w").write("\n".join(sorted(S))); print("latin words",len(S)); sys.exit(0)
cache={}
for l in open(W+"data/xlit_cache.jsonl"): r=json.loads(l); cache[(r["w"],r["lang"])]=r["out"]
LX=json.load(open(W+"data/lexicon_v1.json"))["global"]
CLW=set(w for w,c in LX["generic"])|set(w for w,c in LX["inv"])|set(w for w,c in sorted(LX["brand"],key=lambda x:-x[1])[:700])|set(w for w,c in LX["dx"] if len(w)>=6)
RANGES={"kn":(0x0C80,0x0CFF),"hi":(0x0900,0x097F),"te":(0x0C00,0x0C7F)}
def xl(w,lang): return cache.get((w.lower(),lang))
def script_counts(t): return {l:sum(1 for ch in t if lo<=ord(ch)<=hi) for l,(lo,hi) in RANGES.items()}
WORDRE=re.compile(r"\S+")
def is_clin(w,hw): return len(w)>=4 and (w.lower() in CLW or w.lower() in hw)
# ---- refuter fixes F11/F13/F14 (5 Dec) ----
GEN=set("all other current medicines medicine existing local application vomiting loose motions neuropathic antiseptic stitch wounds already given yellow evening taken thigh repeat package mentioned staff daily home readings large slim soft silver test tests scan blood serum whole sugar pain gastritis examination clinical knees stability both post prandial fasting random count function profile complete tablet tablets syrup cream drops plus forte morning night once twice mild severe normal level levels report reports sample study ultrasound xray x-ray chest lower upper left right full spine joint hand knee package qualitative total panel package after before".split())
def spec_words(phrase): return [w.lower() for w in re.findall(r"[A-Za-z]+",phrase) if len(w)>=5 and w.lower() not in GEN]
def norm_lat(x): return re.sub(r"[^a-z]","",x.lower())
def present(xw,lang,sw,swl):
    """xw (normalised Latin) already written in the Saaras span: Latin vs Latin >=80, or its transliteration matches a Saaras word >=80"""
    if any(fuzz.ratio(xw,y)>=80 for y in swl): return True
    nat=xl(xw,lang); return bool(nat) and any(fuzz.ratio(nat,y)>=80 for y in sw)
def tkey(t,lang):
    n=norm_lat(t)
    if n and LAT.fullmatch(re.sub(r"[^A-Za-z]","",t)): return xl(n,lang) or n
    return strip_punct(t)      # v0.2: the old [^\w] strip deleted Indic vowel signs from native-script keys
def align_tokens(a,b,lang):
    """Needleman-Wunsch over token lists (a=Neon, b=Saaras); returns for each a-index the list of b tokens aligned to it"""
    n,m=len(a),len(b); ka=[tkey(x,lang) for x in a]; kb=[tkey(x,lang) for x in b]; G=-0.5
    D=[[0.0]*(m+1) for _ in range(n+1)]; B=[[0]*(m+1) for _ in range(n+1)]
    for i in range(1,n+1): D[i][0]=i*G; B[i][0]=1
    for j in range(1,m+1): D[0][j]=j*G; B[0][j]=2
    for i in range(1,n+1):
        for j in range(1,m+1):
            sc=fuzz.ratio(ka[i-1],kb[j-1])/50.0-1.0; c=[(D[i-1][j-1]+sc,0),(D[i-1][j]+G,1),(D[i][j-1]+G,2)]; D[i][j],B[i][j]=max(c)
    res=[[] for _ in range(n)]; i,j=n,m
    while i>0 or j>0:
        mv=B[i][j]
        if i>0 and j>0 and mv==0: res[i-1].insert(0,b[j-1]); i-=1; j-=1
        elif i>0 and (mv==1 or j==0): i-=1
        else:
            if i>0: res[i-1].append(b[j-1])
            j-=1
    return res
JUR=collections.defaultdict(list)
for l_ in open(os.path.expanduser("~/oc/fable/jury-20261205/jury.jsonl")):
    j_=json.loads(l_)
    if j_["heldout"] or j_["consult_uid"] in held_u or j_["status"]!="settled": continue
    JUR[j_["consult_uid"]].append((j_["t0"],j_["t1"],[c_["word"] for c_ in j_["clusters"] if c_["state"]=="yes"]))
def confirmed_words(uid,t0,t1,vs):
    cw=set()
    for a_,b_,ws_ in JUR.get(uid,[]):
        if a_-2<=t1 and b_+2>=t0: cw|={x.lower() for w_ in ws_ for x in re.findall(r"[A-Za-z]+",w_)}
    for sp,v in vs: cw|={x.lower() for p in (v.get("picks") or []) for x in re.findall(r"[A-Za-z]+",p)}
    return cw
def verdict_edit(text,lang,picks,choices,none,seg_frac):
    ws_=text.split(); keep=[]
    pk={p.lower() for p in picks}
    for w in ws_:
        wl=re.sub(r"[^A-Za-z]","",w).lower(); drop=False
        for c in choices:
            cl=c.lower()
            if cl in pk: continue
            if (wl and len(wl)>=3 and fuzz.ratio(wl,cl)>=85) or (xl(cl,lang) and w==xl(cl,lang)): drop=True
        if not drop: keep.append(w)
    low=" ".join(keep).lower()
    for p in picks:
        if p.lower() not in low and not (xl(p,lang) and xl(p,lang) in keep): keep.insert(min(len(keep),int(seg_frac*len(keep))),p)
    return " ".join(keep)
VD=os.path.expanduser("~/oc/fable/jury-20261205/"); SPANS={}
for f_ in ("spans.jsonl","spans_a.jsonl","spans_b.jsonl"):
    for l in open(VD+f_): s_=json.loads(l); SPANS[s_["span_id"]]=s_
verd=collections.defaultdict(list); idx_u={json.loads(l)["consult_uid"] for l in open(W+"data/index.jsonl")}
for f_ in sorted(glob.glob(VD+"verdicts/batch_*.json")):
    for v in json.load(open(f_)):
        sp=SPANS.get(v["item_id"])
        if sp and not sp["heldout"] and sp["consult_uid"] in idx_u and sp["consult_uid"] not in held_u and sp["patient_key"] not in held_p and not v.get("cant"): verd[sp["consult_uid"]].append((sp,v))
rep=collections.Counter(); dec=[]; ops=collections.defaultdict(list); segcache={}
idx={json.loads(l)["consult_uid"]:json.loads(l) for l in open(W+"data/index.jsonl")}
for w in ws:
    uid=w["uid"]; assert uid not in held_u and w["patient_key"] not in held_p
    if uid not in segcache: segcache[uid]=load_segments(idx[uid]["saaras"],retag=True)
    segs=segcache[uid]; seg=segs[w["k0"]:w["k1"]+1]; lang=w["lang"]; sa=" ".join(s["text"] for s in seg)
    hw={x for t in H[uid]["terms"] for x in re.findall(r"[a-z]+",t.lower()) if len(x)>=4}
    d={"wid":w["wid"],"uid":uid,"lang":lang,"t0":w["t0"],"t1":w["t1"],"dur":w["dur"],"kinds":w["kinds"],"saaras":sa,"neon":None,"decision":None,"final":sa}
    o=raw.get(w["wid"]); rep["windows"]+=1
    nt=None
    if not o or not o["ok"] or not o["text"]: rep["neon_missing_or_failed"]+=1; d["decision"]="keep_saaras_neon_missing"
    else:
        nt=re.sub(r"\s+"," ",o["text"]).strip(); d["neon"]=nt; nl=[x.lower() for x in LAT.findall(nt)]
        can=H[uid]["canaries"]; hit=None; old_hit=None
        sw_=sa.split(); swl_=[norm_lat(x) for x in sw_ if re.search(r"[A-Za-z]",x)]
        for c in can:                                       # old rule (v1): any canary word, even generic or already in Saaras
            for cw in re.findall(r"[A-Za-z]+",c):
                if len(cw)<4: continue
                if any(len(x)>=4 and fuzz.ratio(x,cw.lower())>=90 for x in nl) or (xl(cw,lang) and xl(cw,lang) in nt.split()): old_hit=c; break
            if old_hit: break
        nl_abs=[x for x in nl if len(x)>=4 and not present(x,lang,sw_,swl_)]       # F13: a canary only counts when Neon wrote it and the Saaras span does not already have it; generic phrases are not decoys
        for c in can:
            for cw in spec_words(c):
                if any(fuzz.ratio(x,cw)>=90 for x in nl_abs) or (xl(cw,lang) and xl(cw,lang) in nt.split() and not any(fuzz.ratio(xl(cw,lang),y)>=85 for y in sw_)): hit=c; break
            if hit: break
        if old_hit and not hit: rep["canary_old_hit_now_clear"]+=1; d["canary_recovered"]=old_hit
        if old_hit: rep["canary_old_hits"]+=1
        sc=script_counts(nt); other=sum(v for k,v in sc.items() if k!=lang)
        L1=len(re.sub(r"\s","",nt)); L0=max(1,len(re.sub(r"\s","",sa)))
        if hit: d["decision"]="discard_canary"; d["canary"]=hit; rep["canary_discards"]+=1; nt=None
        elif other>sc.get(lang,0): d["decision"]="discard_script_mismatch"; rep["script_mismatch_discards"]+=1; nt=None
        elif not (0.4<=L1/L0<=2.6): d["decision"]="discard_length_ratio"; rep["length_ratio_discards"]+=1; nt=None
    final_text=sa; mode=None
    vs=[(sp,v) for sp,v in verd.get(uid,[]) if sp["t1"]>w["t0"] and sp["t0"]<w["t1"]]
    if nt is not None:
        # F14: this consult's candidate/hint word that Neon wrote but Saaras did not: kept only with a jury-settled span or a V verdict; otherwise Saaras's own text is spliced back
        hws={x.lower() for t in H[uid]["terms"] for x in re.findall(r"[A-Za-z]+",t) if len(x)>=5 and x.lower() not in GEN}; conf=confirmed_words(uid,w["t0"],w["t1"],vs)
        sw_=sa.split(); swl_=[norm_lat(x) for x in sw_ if re.search(r"[A-Za-z]",x)]; ntk=nt.split(); badi=[]
        for i_,x_ in enumerate(ntk):
            xw_=norm_lat(x_)
            if len(xw_)>=5 and xw_ in hws and LAT.fullmatch(re.sub(r"[^A-Za-z]","",x_)) and not present(xw_,lang,sw_,swl_) and not any(fuzz.ratio(xw_,c_)>=85 for c_ in conf): badi.append(i_)
        if badi:
            al=align_tokens(ntk,sw_,lang); nn=[]
            for i_,x_ in enumerate(ntk): nn.extend(al[i_] if i_ in badi else [x_])
            nt=" ".join(nn); rep["f14_words_dropped"]+=len(badi); rep["f14_windows"]+=1; d["f14_dropped"]=[norm_lat(ntk[i_]) for i_ in badi]
        ntok=nt.split(); nc_t=[]
        for x in ntok:                                   # non-clinical tokens: lexicon/candidate clinical words are dropped on both sides; other English words are compared in native script
            xw=re.sub(r"[^A-Za-z]","",x)
            if xw and LAT.fullmatch(xw):
                if is_clin(xw,hw): continue
                nat_=xl(xw,lang)
                if nat_: nc_t.append(nat_)
            else: nc_t.append(x)
        nc_neon=" ".join(nc_t)
        sw=sa.split(); clinical_native={xl(x,lang) for x in CLW|hw if xl(x,lang)}
        nc_sa=" ".join(x for x in sw if x not in clinical_native)
        ratio=Levenshtein.normalized_distance(nc_neon,nc_sa); d["nonclin_edit_ratio"]=round(ratio,3)
        if ratio>0.6:
            mode="splice"; out_segs=[s["text"].split() for s in seg]; flat=[(si,wi) for si,s in enumerate(out_segs) for wi in range(len(s))]; nsp=0
            lat_idx=[(i,x) for i,x in enumerate(ntok) if LAT.fullmatch(re.sub(r"[^A-Za-z]","",x) or "1") and len(re.sub(r"[^A-Za-z]","",x))>=3]; assigned=set()
            for i,x in lat_idx:
                xw=norm_lat(x); nat=xl(xw,lang)
                cur=[norm_lat(t) for sg in out_segs for t in sg if re.search(r"[A-Za-z]",t)]
                if any(fuzz.ratio(xw,y)>=80 for y in cur): rep["splice_skip_already_present"]+=1; continue       # F11: Latin compared with Latin first; never insert a token the span already has
                best=None
                if nat:
                    for si,wi in flat:
                        tk_=out_segs[si][wi]
                        if (si,wi) in assigned or re.search(r"[A-Za-z]",tk_): continue
                        sc_=fuzz.ratio(nat,tk_)
                        if best is None or sc_>best[0]: best=(sc_,si,wi)
                if best and best[0]>=80: out_segs[best[1]][best[2]]=xw; assigned.add((best[1],best[2])); nsp+=1
                elif is_clin(xw,hw) and any(fuzz.ratio(xw,c_)>=85 for c_ in confirmed_words(uid,w["t0"],w["t1"],vs)):
                    pos=int(i/max(1,len(ntok))*len(flat)); pos=min(pos,len(flat)-1) if flat else 0
                    if flat: si,wi=flat[pos]; out_segs[si].insert(wi,xw); flat=[(a,b) for a,s_ in enumerate(out_segs) for b in range(len(s_))]; nsp+=1
            d["decision"]="splice"; d["spliced_tokens"]=nsp; rep["spliced_windows"]+=1; d["segs_final"]=[" ".join(s) for s in out_segs]; final_text=" ".join(d["segs_final"])
        else:
            mode="replace"; final_text=nt; d["decision"]="replace"; rep["replaced_windows"]+=1
    # V's verdicts (training spans only): win over Neon and Saaras
    if vs:
        for sp,v in vs:
            frac=min(1,max(0,((sp["t0"]+sp["t1"])/2-w["t0"])/max(1e-3,w["dur"])))
            final_text=verdict_edit(final_text,lang,v.get("picks") or [],v.get("choices") or [],v.get("none"),frac); rep["verdict_applied"]+=1
        d["verdict"]=True
        if mode=="splice": mode="replace"; rep["splice_to_replace_by_verdict"]+=1
        if d["decision"] and d["decision"].startswith(("keep","discard")): mode="replace"
    d["final"]=final_text; d["mode"]=mode
    # clinical tokens: Latin tokens in final vs Saaras window
    fl=[re.sub(r"[^A-Za-z]","",x).lower() for x in final_text.split() if LAT.search(x)]; fl=[x for x in fl if len(x)>=3]
    sa_words=sa.split(); added=[]
    for x in fl:
        nat=xl(x,lang)
        if not any((nat and fuzz.ratio(nat,y)>=80) or y.lower()==x for y in sa_words): added.append(x)
    d["clin_added"]=added; d["clin_added_real"]=[x for x in added if is_clin(x,hw)]
    rep["clin_tokens_final"]+=len(fl); rep["clin_tokens_added_vs_saaras"]+=len(added); rep["clin_tokens_added_real_lexicon_or_candidate"]+=len(d["clin_added_real"])
    changed=(final_text!=sa) and mode is not None
    d["changed"]=changed; rep["changed_windows"]+=int(changed); rep["changed_window_hours"]+=(w["dur"]/3600 if changed else 0)
    if mode=="replace": ops[uid].append({"k0":w["k0"],"k1":w["k1"],"mode":"replace","text":final_text,"lang":lang,"t0":w["t0"],"t1":w["t1"],"wid":w["wid"]})
    elif mode=="splice": ops[uid].append({"k0":w["k0"],"k1":w["k1"],"mode":"splice","segs":d["segs_final"],"wid":w["wid"]})
    dec.append(d)
json.dump(ops,open(W+"data/segs_override.json","w"),ensure_ascii=False)
with open(W+"data/window_decisions.jsonl","w") as f:
    for d in dec: f.write(json.dumps(d,ensure_ascii=False)+"\n")
rep={k:(round(v,3) if isinstance(v,float) else v) for k,v in rep.items()}
json.dump(rep,open(W+"data/merge_report.json","w"),indent=1); print(json.dumps(rep,indent=1))
