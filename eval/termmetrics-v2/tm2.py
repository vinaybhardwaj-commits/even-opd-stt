"""term_metrics v2 core: script-from-Unicode-block romanisation, phonetic normalisation, variant fuzzy matcher. Read-only on all inputs."""
import os,sys,re,json,csv,unicodedata,functools,collections,bisect
sys.dont_write_bytecode=True
from rapidfuzz import fuzz,process
from aksharamukha import transliterate
BLOCKS=[(0x0900,0x097F,"Devanagari"),(0x0980,0x09FF,"Bengali"),(0x0A00,0x0A7F,"Gurmukhi"),(0x0A80,0x0AFF,"Gujarati"),(0x0B00,0x0B7F,"Oriya"),(0x0B80,0x0BFF,"Tamil"),(0x0C00,0x0C7F,"Telugu"),(0x0C80,0x0CFF,"Kannada"),(0x0D00,0x0D7F,"Malayalam")]
def block(ch):
    o=ord(ch)
    for a,b,n in BLOCKS:
        if a<=o<=b: return n
    return None
@functools.lru_cache(maxsize=None)
def _tr(script,run):
    try: s=transliterate.process(script,"ISO",run)
    except Exception: return ""
    s=unicodedata.normalize("NFKD",s.lower())
    s=re.sub("[̀-ͯ]","",s)
    # ISO 'c' (and 'ch' = aspirated) is the affricate 'ch'; mark with 'C' so Latin c/k/s rules do not touch it
    s=s.replace("ch","C").replace("c","C")
    if script=="Tamil": s=s.replace("C","s")   # Tamil has one sibilant letter used for s/ch/sh in loan words
    return re.sub(r"[^a-zC]","",s)
@functools.lru_cache(maxsize=None)
def roman(w):
    """word -> lowercase ascii romanisation; per-character-run script from the Unicode block (never from a language tag)."""
    out=[];run="";rs=None
    def flush():
        nonlocal run,rs
        if run: out.append(_tr(rs,run) if rs else re.sub(r"[^a-z]","",unicodedata.normalize("NFKD",run.lower()).encode("ascii","ignore").decode()).replace("ch","C"))
        run="";rs=None
    for ch in w:
        cat=unicodedata.category(ch)
        if ch in "‌‍": continue
        if not (cat[0] in "LM"): continue
        b=block(ch)
        if b!=rs: flush(); rs=b
        run+=ch
    flush()
    return "".join(out)
def ph(s):
    """phonetic normal form 1: aspirates, vowel length, v/w, ph/f, z/j, c, x, q, y folded. input a-zC (C = affricate)"""
    s=s.lower() if False else s
    s=s.replace("sch","sk").replace("tch","C").replace("sh","s").replace("zh","j").replace("ch","C")
    for a,b in (("ph","f"),("bh","b"),("th","t"),("dh","d"),("kh","k"),("gh","g"),("jh","j"),("ck","k"),("q","k"),("x","ks"),("z","j"),("w","v"),("y","i")): s=s.replace(a,b)
    s=re.sub(r"c(?=[eiy])","s",s).replace("c","k")
    for a,b in (("ee","i"),("oo","u"),("aa","a"),("ii","i"),("uu","u"),("ai","e"),("ei","e"),("au","o"),("ou","o"),("ea","i")): s=s.replace(a,b)
    s=re.sub(r"(.)\1+",r"\1",s)
    return s
def ph2(s1):
    """normal form 2: vowel-class fold + schwa: e->i, o->u, vowel runs -> 'a', final schwa dropped, medial 'a' between consonants kept as a single vowel"""
    s=s1.replace("e","i").replace("o","u")
    s=re.sub(r"[aiu]+","a",s)
    if len(s)>3 and s.endswith("a"): s=s[:-1]
    return s
FORMS={"tablet","tablets","tab","syrup","drops","drop","granules","capsule","capsules","cap","cream","gel","injection","inj","solution","suspension","powder","lotion","ointment","sachet","sachets","oral","forte","plus","ointment","spray","rinse","soap","wash","shampoo","od","bd","tds","sr","xr","mr","dsr","ds","sodium","potassium","chloride","acid","hydrochloride","hcl","vitamin","vit","extract","calcium","magnesium","and","with","or","the","for","gm","mg","ml","dose","tabs","caps","respules","nebules","rotacaps","eye","ear","nasal","gargle","mouthwash","oint","lozenges","liquid","kit","pack","combo","strip"}
TAILS={"test","tests","scan","level","levels","profile","count","routine","study","screening"}
def toks(t):
    t=re.sub(r"\(.*?\)"," ",t)
    return re.findall(r"[A-Za-z]+",t)
_DFJ=json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)),"word_df.json")))
DF=_DFJ["df"]; DF_STOP=20
def dfreq(tok):
    x=ph(roman(tok.lower())); return max(DF.get(x,0),DF.get(x.rstrip("s"),0))
def variants(row,use_alias=True,use_heard=True):
    """list of variant token-lists: brand/term, term minus form words, parenthesised generic, heard_as, aliases (>=5 chars, not form words)"""
    V=[];seen=set()
    def add(tk,primary=False):
        tk=[x for x in tk if x]
        if not tk: return
        k="".join(ph(roman(x.lower())) for x in tk)
        if not primary and len(k)<5: return    # short non-primary variants (single letters, 'Pan') are too promiscuous
        if k and k not in seen: seen.add(k); V.append(tk)
    t=row["term"]; tk=toks(t); add(tk,True)
    core=[x for x in tk if x.lower() not in FORMS]
    while core and core[-1].lower() in TAILS: core=core[:-1]
    if core and core!=tk and len("".join(core))>=5: add(core)
    for par in re.findall(r"\((.*?)\)",t):
        p=[x for x in toks(par) if x.lower() not in FORMS]
        if p and sum(len(x) for x in p)>=5: add(p)
    if use_heard and row.get("heard_as"):
        h=toks(row["heard_as"]); hc=[x for x in h if x.lower() not in FORMS]
        add(h)
        if hc: add(hc)
    if use_alias:
        for a in row.get("aliases") or []:
            at=[x for x in toks(a) if x.lower() not in FORMS]
            if at and any(len(x)>=7 and dfreq(x)<DF_STOP for x in at): add(at)   # generic names only: a rare >=7-letter token, never a common word
    return V
MAXK=6
class Words:
    """one engine x consult: time-ordered words with both normal forms and k-gram span strings"""
    def __init__(self,tw):
        tw=[x for x in tw if x[1]]; tw.sort(key=lambda x:x[0])
        self.orig=[x[2] if len(x)>2 else x[1] for x in tw]
        self.t=[x[0] for x in tw]; self.w1=[ph(x[1]) for x in tw]; self.w2=[ph2(x) for x in self.w1]
        self.S1={k:["".join(self.w1[i:i+k]) for i in range(0,max(0,len(tw)-k+1))] for k in range(1,MAXK+1)}
        self.S2={k:["".join(self.w2[i:i+k]) for i in range(0,max(0,len(tw)-k+1))] for k in range(1,MAXK+1)}
    def rng(self,lo,hi):
        if lo is None: return 0,len(self.t)
        return bisect.bisect_left(self.t,lo),bisect.bisect_right(self.t,hi)
def vkeys(tk):
    k1="".join(ph(roman(x.lower())) for x in tk); return k1,ph2(k1),len(tk)
from rapidfuzz.distance import Indel
def single_positions(tk):
    """char ranges (in the form-1 key) of single-letter tokens such as the A in 'Hepatitis A' / D in 'Vitamin D'; these must survive alignment"""
    pos=[];o=0
    for x in tk:
        p=ph(roman(x.lower()))
        if len(x)==1 and p: pos.append((o,o+len(p)))
        o+=len(p)
    return pos
def _keeps(k1,sp,pos):
    for op in Indel.opcodes(k1,sp):
        if op.tag=="delete" and any(op.src_start<e and op.src_end>b for b,e in pos): return False
    return True
def score_variants(V,wd,lo=None,hi=None):
    """-> list of (len_key1, best_ratio_form1, best_ratio_form2) per variant"""
    i0,i1=wd.rng(lo,hi); out=[]
    for tk in V:
        k1,k2,n=vkeys(tk); b1=b2=0; pos=single_positions(tk) if n>1 else []
        for k in range(max(1,n-1),min(MAXK,n+1)+1):
            a,b=i0,i1-k+1
            if b<=a: continue
            L1=wd.S1[k][a:b]
            if pos:
                for sp,sc,_ in process.extract(k1,L1,scorer=fuzz.ratio,limit=8):
                    if _keeps(k1,sp,pos): b1=max(b1,sc); break
            else:
                r=process.extractOne(k1,L1,scorer=fuzz.ratio)
                if r: b1=max(b1,r[1])
                r=process.extractOne(k2,wd.S2[k][a:b],scorer=fuzz.ratio)
                if r: b2=max(b2,r[1])
        out.append((len(k1),b1,b2))
    return out
PARAMS={"T1":84,"T2":94,"short":5}
def decide(sv,P=None):
    P=P or PARAMS
    for L,b1,b2 in sv:
        if L<P["short"]:
            if b1>=100: return True
        else:
            if b1>=P["T1"] or b2>=P["T2"]: return True
    return False
# ---- transcripts
FABLE=os.path.expanduser("~/oc/fable/"); NV2=FABLE+"nextevent-v2-20261205/"; NV1=FABLE+"nextevent-20261205/"; SW=FABLE+"sttft-v2-20261205/"
def tsv(p):
    with open(p,newline="") as f: return list(csv.DictReader(f,delimiter="\t"))
def hyp_words(segs):
    out=[]
    for s in segs:
        ws=(s.get("text") or "").split()
        if not ws: continue
        d=(s["end"]-s["start"])/len(ws)
        for i,w in enumerate(ws):
            r=roman(w)
            if r: out.append((s["start"]+i*d,r,w))
    return out
def saaras_segs(p):
    t=json.load(open(p))
    return [{"start":s["extras"]["clip_t0_s"],"end":s["extras"]["clip_t1_s"],"text":s["text"]} for s in t["segments"] if s.get("extras",{}).get("clip_t0_s") is not None]
def engine_path(engine,uid,H):
    if engine in("saaras","saaras_fill"):
        p=H[uid].get("saaras_path")
        if (not p) and engine=="saaras_fill":
            fs={r["consult_uid"]:r["status"] for r in tsv(FABLE+"saarasfill-20261205/manifest.tsv")}
            if fs.get(uid)=="ok": p=FABLE+"saarasfill-20261205/tx/%s.json"%uid
        return p if p and os.path.exists(p) else None
    p={"mini":NV1+"mini_tx/%s.json","mini_ctc_base":SW+"data/ft_tx/ctcbase/%s.json","ft_v2_nohint":SW+"data/ft_tx/nohint/%s.json","ft_v2_hint":SW+"data/ft_tx/hint/%s.json"}[engine]%uid
    return p if os.path.exists(p) else None
def load_words(engine,uid,H):
    p=engine_path(engine,uid,H)
    if not p: return None
    segs=saaras_segs(p) if engine.startswith("saaras") else json.load(open(p))["segments"]
    return hyp_words(segs)

def loose_cands(V,wd,lo=None,hi=None,top=4):
    """display helper for hand labelling: best spans (any variant) by loose score; returns [(score,start_idx,k,orig_text,roman_text)]"""
    i0,i1=wd.rng(lo,hi); res={}
    for tk in V:
        k1,k2,n=vkeys(tk)
        for k in range(max(1,n-1),min(MAXK,n+1)+1):
            a,b=i0,i1-k+1
            if b<=a: continue
            for (kk,S) in ((k1,wd.S1[k]),(k2,wd.S2[k])):
                for _,sc,idx in process.extract(kk,S[a:b],scorer=fuzz.ratio,limit=3,score_cutoff=58):
                    key=(a+idx,k); res[key]=max(res.get(key,0),sc)
    out=sorted(((sc,i,k) for (i,k),sc in res.items()),reverse=True)
    sel=[];used=[]
    for sc,i,k in out:
        if any(abs(i-j)<=1 for j in used): continue
        used.append(i); sel.append((round(sc),i,k," ".join(wd.orig[i:i+k]),"".join(wd.w1[i:i+k])))
        if len(sel)>=top: break
    return sel
