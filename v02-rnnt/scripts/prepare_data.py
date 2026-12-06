"""Step 1 (text side): Saaras v4 segment text -> training utterances (<=20 s, cut on Saaras boundaries), native-script targets. Needs no audio. Writes data/utts.jsonl, data/prep_report.json.
IndicXlit (ai4bharat-transliteration==1.1.3, venv_xlit) transliterates Latin words to the utterance's script.
F8 numbers: every number becomes a SLOT with two spoken forms (idiomatic native words / transliterated English words, numwords.py); align_score.py lets the audio (CTC lattice score) pick per utterance.
  Rows keep 'text_tpl' (slots as placeholder words), 'slots' (resolved native-script word strings) and 'text' (all-native default). Only numbers numwords cannot spell drop the row (drop_number_unspellable).
F9 clinical labels: NO text-side fuzzy correction any more. Each POSITIVE label (train_use=positive: spoken, with t_sec and target_text) that falls inside an utterance is attached to it as
  'labs' = {term, t_rel, variants (target_text / term transliterated to the utterance script; heard_as as an extra variant), jury state}, plus 'decoys' (terms the labels say were NOT spoken, for margin
  calibration). The decision to replace / insert is made in align_score.py against the audio (base CTC model).
F7: runs on the FULL index (asserted); SMOKE_CONSULTS is refused unless SMOKE_OK=1."""
import os,sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from common import *; from seglib import load_segments,group,apply_override,apply_long_split
import unicodedata,subprocess,collections,random
from numwords import spell_text,PH,ph_index,EN_WORDS,EN_NATIVE
from rapidfuzz import fuzz
LOG=W+"logs/prepare_data.log"; PY_X=W+"venv_xlit/bin/python"
RANGES={"kn":(0x0C80,0x0CFF),"hi":(0x0900,0x097F),"te":(0x0C00,0x0C7F)}
JURY=os.path.expanduser("~/oc/fable/jury-20261205/jury.jsonl")
def script_of(ch,lang):
    o=ord(ch); lo,hi=RANGES[lang]
    if lo<=o<=hi: return "own"
    if ch.isascii() and ch.isalpha(): return "latin"
    return "other"
def clean(text,lang):
    out=[];fl=set()
    for ch in text:
        c=unicodedata.category(ch)
        if c[0] in "LM":
            s=script_of(ch,lang)
            if s=="other": fl.add("foreign_script")
            out.append(ch)
        elif c[0]=="N": fl.add("digit"); out.append(ch)
        elif ch in "‌‍": out.append("")
        else: out.append(" ")
    return re.sub(r"\s+"," ","".join(out)).strip(),fl
LAT=re.compile(r"[A-Za-z]+")
def latin_words(t): return set(m.lower() for m in LAT.findall(PH.sub(" ",t)))
def letters_only(s): return re.sub(r"\s+"," ",re.sub(r"[^A-Za-zऀ-ॿఀ-೿ ]"," ",re.sub(r"\(.*?\)"," ",s))).strip()
X3={}
if os.path.exists(W+"data/xlit_top3.jsonl"):
    for l_ in open(W+"data/xlit_top3.jsonl"):
        r_=json.loads(l_); fs=[]
        for o_ in r_["outs"]:
            if o_ and o_ not in fs and not re.search(r"[A-Za-z]",o_): fs.append(o_)
        X3[(r_["w"],r_["lang"])]=fs
FT={}
if os.path.exists(W+"data/form_table.json"):
    for k_,v_ in json.load(open(W+"data/form_table.json")).items(): FT[tuple(k_.split("|"))]=v_["forms"]      # F15: corpus-attested spelling first, generated forms after
_LXG=json.load(open(W+"data/lexicon_v1.json"))["global"]
COMMON=set("all other current medicines medicine existing local application vomiting loose motions already given yellow evening taken thigh repeat package mentioned staff daily home readings large slim soft silver test tests scan blood serum whole sugar pain examination clinical both post fasting random count function profile complete tablet tablets syrup cream drops plus forte morning night once twice mild severe normal level levels report reports sample study full spine joint hand knee after before first second patient water follow control health hospital treatment general physical stress procedure checkup specific multiple medication pressure surgery stomach swelling weakness bleeding alcohol protein fatty stroke kidney relief doctor problem time today please sorry thank thanks right left good fine sure really actually little weight height heart".split())-{"sugar","blood","heart"}-set("pressure surgery swelling weakness bleeding stroke kidney alcohol protein stomach medication procedure".split())
CLINSET=set()
for _k in ("generic","brand"): CLINSET|={w for w,c in _LXG[_k] if re.fullmatch(r"[a-z]{5,}",w)}
for _k in ("inv","dx"):
    for w,c in _LXG[_k]: CLINSET|={x for x in re.findall(r"[a-z]{6,}",w.lower())}
CLINSET-=COMMON
HW={}
_hp=W+"data/windows_hints.json"
if os.path.exists(_hp):
    for u_,v_ in json.load(open(_hp)).items(): HW[u_]={x.lower() for t in v_["terms"] for x in re.findall(r"[A-Za-z]{5,}",t)}-COMMON
def ph_tok(i):
    n=i+1; d=[]
    while n>0: r=(n-1)%26+1; d.append(chr(64+r)); n=(n-r)//26
    t="NQ"+"".join(reversed(d))+"QN"; assert ph_index(t)==i; return t
def main():
    held_p=heldout_patients(); held_u=heldout_uids()
    idx=[json.loads(l) for l in open(W+"data/index.jsonl")]; n_index=len(idx)
    assert not any(i["consult_uid"] in held_u or i["patient_key"] in held_p for i in idx)
    if os.environ.get("SMOKE_CONSULTS"):
        assert os.environ.get("SMOKE_OK")=="1","F7: refusing a smoke subset without SMOKE_OK=1 (it would leave stale partial data for a driver resume)"
        n=int(os.environ["SMOKE_CONSULTS"]); posc={r["consult_uid"] for r in map(json.loads,open(LAB+"labels.jsonl")) if r["train_use"]=="positive"}
        idx=[i for i in idx if i["consult_uid"] in posc][:n]; log("SMOKE: %d consults with positive labels"%len(idx),LOG)
    labels=collections.defaultdict(list)
    for l in open(LAB+"labels.jsonl"):
        r=json.loads(l); labels[r["consult_uid"]].append(r)
    jury=collections.defaultdict(list)
    for l in open(JURY):
        j=json.loads(l)
        if not j.get("heldout"): jury[j["consult_uid"]].append(j)
    OPS=json.load(open(W+"data/segs_override.json")) if os.path.exists(W+"data/segs_override.json") else {}; rep=collections.Counter(); G=[]
    SPLIT=json.load(open(W+"data/segs_split.json")) if os.path.exists(W+"data/segs_split.json") else {}; rep["long_split_consults"]=len(SPLIT)
    for i in idx:
        for n_,g in enumerate(group(apply_long_split(apply_override(load_segments(i["saaras"],retag=True),OPS.get(i["consult_uid"],[])),SPLIT.get(i["consult_uid"],[])))):
            rep["groups_total"]+=1; g["uid"]=i["consult_uid"]; g["split"]=i["split"]; g["n_in_consult"]=n_; G.append(g)
    def labs_in(g): return [r for r in labels[g["uid"]] if r.get("t_sec") is not None and g["t0"]-0.5<=r["t_sec"]<=g["t1"]+0.5]
    def cand_strings(r):
        c=[]
        for s in (r.get("target_text"),r.get("term")):
            if not s: continue
            s=re.sub(r"\(.*?\)"," ",s); s=re.sub(r"[^A-Za-z ]"," ",s); s=re.sub(r"\s+"," ",s).strip()
            if s and len(s.split())<=4 and s.lower() not in [x.lower() for x in c]: c.append(s)
        return c
    def heard_string(r):
        h=r.get("heard_as") or ""; s=letters_only(h)
        return s if s and len(s.split())<=6 and s.lower() not in [x.lower() for x in cand_strings(r)] else None
    decoy_rng=random.Random(5); dec_by_uid={}
    for uid,rs in labels.items():
        neg=[r for r in rs if r["train_use"] in ("negative","negative_confirmed") and r.get("term")]; decoy_rng.shuffle(neg); dec_by_uid[uid]=neg[:2]
    need=set(); slotlangs=set()
    for g in G:
        spt,sl,ok=spell_text(g["text"],g["lang"]); g["sp"]=spt; g["slots_raw"]=sl; g["num_ok"]=ok
        c,fl=clean(spt,g["lang"]); g["clean"]=c; g["flags"]=sorted(fl)
        for w in latin_words(c): need.add((w,g["lang"]))
        if sl: slotlangs.add(g["lang"]); [need.add((w,g["lang"])) for s in sl for w in s["native"]+s["english"] if re.fullmatch(r"[a-z]+",w)]
        for r in labs_in(g):
            if r["train_use"]=="positive":
                for s in cand_strings(r)+([heard_string(r)] if heard_string(r) else []):
                    for w in latin_words(s): need.add((w,g["lang"]))
                for d in dec_by_uid.get(g["uid"],[]):
                    for s in cand_strings(d)[:1]:
                        for w in latin_words(s): need.add((w,g["lang"]))
    for l in slotlangs:
        for w in EN_WORDS: need.add((w,l))
    cache_p=W+"data/xlit_cache.jsonl"; cache={}
    if os.path.exists(cache_p):
        for l in open(cache_p): r=json.loads(l); cache[(r["w"],r["lang"])]=r["out"]
    todo=[k for k in need if k not in cache]
    log("latin words needing transliteration: %d (cached %d)"%(len(todo),len(need)-len(todo)),LOG)
    if todo:
        tin=W+"data/xlit_in.jsonl"
        with open(tin,"w") as f:
            for w,l in sorted(todo): f.write(json.dumps({"w":w,"lang":l})+"\n")
        r=subprocess.run([PY_X,"-B",W+"scripts/xlit_batch.py",tin,cache_p],capture_output=True,text=True,timeout=40000)
        log("xlit rc=%s %s"%(r.returncode,r.stdout[-80:]),LOG)
        for l in open(cache_p): r=json.loads(l); cache[(r["w"],r["lang"])]=r["out"]
    def tl(t,lang):
        def sub(m): return (FT.get((m.group(0).lower(),lang)) or [cache.get((m.group(0).lower(),lang))])[0] or ""
        parts=[]
        for w in t.split():
            parts.append(w if PH.fullmatch(w) else re.sub(r"\s+"," ",LAT.sub(sub,w)).strip())
        return " ".join(x for x in parts if x)
    def jury_state(r,uid):
        t=r["t_sec"]; sp=[j for j in jury.get(uid,[]) if j["t0"]-2<=t<=j["t1"]+2]
        if not sp: return "no_jury_span"
        for j in sp:
            for c in j["clusters"]:
                if fuzz.token_set_ratio(c["word"].lower(),(r["term"] or "").lower())>=80 or fuzz.token_set_ratio(c["word"].lower(),(r.get("target_text") or "").lower())>=80:
                    return "settled_yes" if (j["status"]=="settled" and c["state"]=="yes") else ("settled_no" if j["status"]=="settled" and c["state"]=="no" else "unresolved")
        return "jury_term_not_matched"
    out=[]
    for g in G:
        why=None
        if not g["num_ok"]: why="number_unspellable"
        elif "foreign_script" in g["flags"]: why="foreign_script"
        elif "digit" in g["flags"]: why="other_numeric_symbol"
        else:
            labs=labs_in(g)
            if any(r.get("time_conflict") for r in labs): why="time_conflict"
        if why: rep["drop_"+why]+=1; continue
        cl_slots=[]; ctoks=[]
        for w_ in g["clean"].split():                       # v2: a Latin (clinical/English) word with >=2 distinct IndicXlit forms becomes a slot; the audio (lattice logp) picks the form in align_score
            clin_=LAT.fullmatch(w_) and (w_.lower() in CLINSET or w_.lower() in HW.get(g["uid"],()))      # F15: only clinical words become slots; common English words stay single-form plain text
            f_=None
            if clin_:
                f_=[x for x in dict.fromkeys(FT.get((w_.lower(),g["lang"]),[])+X3.get((w_.lower(),g["lang"]),[])) if x]
            if f_ and len(f_)>=2:
                cl_slots.append({"native":f_[0],"english":f_[1],"alt":f_[2] if len(f_)>2 else None,"clin":True,"word":w_.lower()}); ctoks.append(ph_tok(len(g["slots_raw"])+len(cl_slots)-1))
            else: ctoks.append(w_)
        tpl=tl(" ".join(ctoks),g["lang"]); slots=[]
        for s in g["slots_raw"]:
            def res(ws):
                o=[]
                for w in ws:
                    x=(EN_NATIVE[g["lang"]].get(w) or cache.get((w,g["lang"])) or "") if re.fullmatch(r"[a-z]+",w) else w
                    if not x: return None
                    o.append(x)
                return " ".join(o)
            slots.append({"native":res(s["native"]),"english":res(s["english"])})
        if any(s["native"] is None for s in slots): rep["drop_number_unresolved"]+=1; continue
        slots.extend(cl_slots); rep["clin_slots"]+=len(cl_slots)
        def render(t): return " ".join(slots[ph_index(w)]["native"] if PH.fullmatch(w) else w for w in t.split())
        text=render(tpl)
        if re.search(r"[A-Za-z]",text) or not text: rep["drop_untransliterated"]+=1; continue
        if len(text.replace(" ",""))<3: rep["drop_short"]+=1; continue
        dur=g["t1"]-g["t0"]; rate=len(text.replace(" ",""))/dur
        if dur>20.0: rep["drop_over20s"]+=1; continue
        if rate<2.0 or rate>30.0: rep["drop_rate_implausible"]+=1; continue
        L=[]
        for r in labs_in(g):
            if r["train_use"]!="positive": continue
            vs=[]; 
            for s in cand_strings(r):
                v=tl(s,g["lang"])
                if v and not re.search(r"[A-Za-z]",v) and v not in vs: vs.append(v)
            hs=heard_string(r); hv=tl(hs,g["lang"]) if hs else None
            if hv and (re.search(r"[A-Za-z]",hv) or hv in vs): hv=None
            js=jury_state(r,g["uid"]); rep["pos_in_segments"]+=1; rep["pos_jury_"+js]+=1
            if not vs and not hv: rep["pos_no_variant"]+=1; continue
            L.append({"term":r["term"],"type":r["type"],"t_rel":round(r["t_sec"]-g["t0"],2),"variants":vs,"heard_variant":hv,"jury":js})
        D=[]
        if L:
            for d in dec_by_uid.get(g["uid"],[]):
                cs=cand_strings(d)[:1]; dv=tl(cs[0],g["lang"]) if cs else None
                if dv and not re.search(r"[A-Za-z]",dv): D.append({"term":d["term"],"variants":[dv]})
        out.append({"id":"%s_%03d"%(g["uid"],g["n_in_consult"]),"uid":g["uid"],"split":g["split"],"lang":g["lang"],"t0":round(g["t0"],2),"t1":round(g["t1"],2),"dur":round(dur,2),"text":text,"text_tpl":tpl,"slots":slots,"labs":L,"decoys":D,"saaras_text":g["text"]})
        rep["kept_"+g["lang"]]+=1; rep["kept_with_number_slots"]+=int(bool(slots)); rep["kept_hours_%s"%g["split"]]+=dur/3600
    cons=collections.Counter(o["uid"] for o in out)
    rep["index_consults"]=n_index; rep["consults_processed"]=len(idx); rep["utts_consults"]=len(cons); rep["index_consults_without_utts"]=len(idx)-len(cons)
    if not os.environ.get("SMOKE_CONSULTS"): assert len(idx)==n_index==sum(1 for _ in open(W+"data/index.jsonl")),"F7: utts must be built from the full index"
    with open(W+"data/utts.jsonl","w") as f:
        for o in out: f.write(json.dumps(o,ensure_ascii=False)+"\n")
    rep={k:(round(v,2) if isinstance(v,float) else v) for k,v in rep.items()}
    json.dump(rep,open(W+"data/prep_report.json","w"),indent=1); log("prep: "+json.dumps(rep),LOG)
main()
