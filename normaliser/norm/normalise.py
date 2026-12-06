"""Clinical text normaliser + script lock (post-decode). Frozen rules live here; parameters in PARAMS.
Tuned on TRAIN/DEV text only. Every substitution is returned in a log list."""
import os,sys,re,json,collections,unicodedata,functools
sys.dont_write_bytecode=True
F=os.path.expanduser("~/oc/fable/"); HERE=os.path.dirname(os.path.abspath(__file__))+"/../"
sys.path.insert(0,F+"termmetrics-v2-20261206")
import tm2
from tm2 import roman,ph,ph2,block
from rapidfuzz import fuzz
PARAMS={"use_learned":False,"fuzzy":91,"fuzzy_latin":93,"margin":5,"minlen_fuzzy":8,"minlen_exact":5,"max_span":3}
LANGBLOCK={"kn":"Kannada","hi":"Devanagari","te":"Telugu","mr":"Devanagari","ml":"Malayalam","ta":"Tamil","bn":"Bengali","gu":"Gujarati"}
LETTER={"a":"ei","b":"bi","c":"si","d":"di","e":"i","f":"ef","g":"ji","h":"eC","i":"ai","j":"je","k":"ke","l":"el","m":"em","n":"en","o":"o","p":"pi","q":"kiu","r":"ar","s":"es","t":"ti","u":"iu","v":"vi","w":"dablu","x":"eks","y":"vai","z":"ji","0":"ziro","1":"van","2":"tu","3":"tri","4":"for","5":"faiv","6":"siks","7":"seven","8":"eit","9":"nain"}
def wscript(w):
    c=collections.Counter()
    for ch in w:
        if unicodedata.category(ch)[0] not in "LM": continue
        c[block(ch) or ("Latin" if ch.isascii() or unicodedata.name(ch,"").startswith("LATIN") else "Other")]+=1
    return c.most_common(1)[0][0] if c else None
_MK="".join(re.escape(chr(i)) for i in range(0x0900,0x0E00) if unicodedata.category(chr(i))[0]=="M")
_P=re.compile(r"^([^\w%s]*)(.*?)([^\w%s]*)$"%(_MK,_MK),re.U)
def split_punct(tok):
    m=_P.match(tok); return m.group(1),m.group(2),m.group(3)
def key(ws): return ph("".join(roman(w.lower()) for w in ws))
# ---------------- English vocab (train-side) for Latin lock
@functools.lru_cache(maxsize=1)
def en_vocab():
    p=HERE+"work/en_vocab.json"
    if os.path.exists(p): return json.load(open(p))
    cnt=collections.Counter()
    for l in open(F+"whisperft-20261206/data/train_final.jsonl"):
        r=json.loads(l)
        for w in re.findall(r"[A-Za-z]+",r["text"].lower()): cnt[w]+=1
    by={}
    for w,n in cnt.items():
        if n<3: continue
        k=ph(roman(w))
        if k and (k not in by or cnt[by[k]]<n): by[k]=w
    json.dump(by,open(p,"w")); return by
@functools.lru_cache(maxsize=1)
def en_vocab2():
    p=HERE+"work/en_vocab2.json"
    if os.path.exists(p): return json.load(open(p))
    cnt=collections.Counter()
    for l in open(F+"whisperft-20261206/data/train_final.jsonl"):
        for w in re.findall(r"[A-Za-z]+",json.loads(l)["text"].lower()): cnt[w]+=1
    by={}
    for w,n in cnt.items():
        if n<5 or len(w)<2: continue
        k=ph2(ph(roman(w)))
        if k and (k not in by or cnt[by[k]]<n): by[k]=w
    json.dump(by,open(p,"w")); return by
@functools.lru_cache(maxsize=1)
def en_rev():
    p=HERE+"work/en_rev.json"
    return json.load(open(p)) if os.path.exists(p) else {}
def latin_lock_word(w):
    """non-Latin word in an English context -> Latin: snap to the English vocab by phonetic key, else plain romanisation"""
    r=roman(w)
    if not r: return w,"none"
    if wscript(w)=="Devanagari" and r.endswith("a") and unicodedata.category(w[-1])[0]=="L": r=r[:-1]   # Hindi drops the final inherent schwa
    k=ph(r)
    v=en_rev().get(k) if PARAMS["use_learned"] else None
    if v: return v,"learned"
    v=en_vocab().get(k)
    if v: return v,"vocab"
    v=en_vocab2().get(ph2(k))
    if v: return v,"vocab2"
    return r.replace("C","ch"),"roman"
def indic_lock_word(w,target_block):
    """word in a wrong Indic script -> target Indic script (script-to-script, same sounds)"""
    from aksharamukha import transliterate
    sb=wscript(w)
    try: return transliterate.process(sb,target_block,w)
    except Exception: return w
def lock_tokens(toks,lang,seg_lang=None,log=None):
    """toks: list of whitespace tokens. lang = consult lang code (kn/hi/te/en/None). seg_lang = decoder-reported segment language"""
    tgt="en" if (seg_lang=="en" or lang=="en") else lang
    out=[]
    for t in toks:
        a,w,b=split_punct(t); s=wscript(w)
        if not w or s is None: out.append(t); continue
        if tgt=="en" and s!="Latin":
            n,why=latin_lock_word(w); out.append(a+n+b); log is not None and log.append({"rule":"lock_latin","src":w,"dst":n,"how":why}); continue
        if tgt in LANGBLOCK and s not in("Latin",LANGBLOCK[tgt]) and s in set(LANGBLOCK.values())|{"Bengali","Gurmukhi","Oriya","Tamil","Gujarati","Malayalam"}:
            n=indic_lock_word(w,LANGBLOCK[tgt]); out.append(a+n+b); log is not None and log.append({"rule":"lock_script","src":w,"dst":n,"how":s+">"+LANGBLOCK[tgt]}); continue
        out.append(t)
    return out
@functools.lru_cache(maxsize=1)
def en_words():
    p=HERE+"work/en_words.json"
    if os.path.exists(p): return set(json.load(open(p)))
    cnt=collections.Counter()
    for l in open(F+"whisperft-20261206/data/train_final.jsonl"):
        for w in re.findall(r"[A-Za-z]+",json.loads(l)["text"].lower()): cnt[w]+=1
    ws=sorted(w for w,n in cnt.items() if n>=3); json.dump(ws,open(p,"w")); return set(ws)
@functools.lru_cache(maxsize=1)
def native_protect():
    p=HERE+"work/native_protect.json"
    if os.path.exists(p): return set(json.load(open(p)))
    cnt=collections.Counter()
    for l in open(F+"sttft-v2-20261205/data/train.jsonl"):
        for w in json.loads(l)["text"].split():
            w=split_punct(w)[1]
            if w and wscript(w)!="Latin": cnt[w]+=1
    ws=sorted(w for w,n in cnt.items() if n>=15); json.dump(ws,open(p,"w")); return set(ws)
# ---------------- lexicon index
class Lex:
    def __init__(s,path=HERE+"work/lex_base.json",xlit=HERE+"work/lex_xlit.json"):
        d=json.load(open(path))["entries"]; X=json.load(open(xlit)) if os.path.exists(xlit) else {}
        L=json.load(open(F+"sttft-v2-20261205/data/lexicon_v1.json")); s.protect=set(L["protect"])|set(L["avoid"])
        s.common={i for i,e in enumerate(d) if e['kind'] in('brand','generic','dx','test') and e['canon'].lower() in s.protect}
        s.E=d;  s.nt=[len(re.findall(r'[A-Za-z0-9]+',e['canon'])) if e['kind']!='abbr' else 0 for e in d]; s.k1={}; s.k2=collections.defaultdict(set); s.by=collections.defaultdict(list)
        def reg(k,i,form):
            if len(k)<PARAMS["minlen_exact"]: return
            s.k1.setdefault(k,set()).add(i); s.k2[ph2(k)].add(i); s.by[(k[0],len(k))].append((k,i))
        for i,e in enumerate(d):
            toks=re.findall(r"[A-Za-z0-9]+",e["canon"]); core=[t for t in toks if t.lower() not in tm2.FORMS and t.lower() not in tm2.TAILS and not t.isdigit()] or toks
            variants=[core]
            if e["kind"]=="abbr":
                letters=re.sub(r"[^A-Za-z0-9]","",e["canon"]).lower(); variants=[["".join(LETTER.get(c,c) for c in letters)]]
                if letters=="hba1c": variants+= [["eC","bi","ei","van","si"],["eC","bi","ei","vana","si"]]
                for f in e["forms"]: variants.append([LETTER.get(x.lower(),x) if len(x)==1 else x for x in re.findall(r"[A-Za-z0-9]+",f)])
            for v in variants:
                if e["kind"]=="abbr": s.k1  # letter-name keys
                reg(ph("".join(roman(x.lower()) for x in v)),i,e["canon"])
            if e["kind"]!="abbr":
                for lang in ("hi","kn","te"):
                    if all(t.lower() in X for t in core):
                        for j in range(2):
                            fs=[(X[t.lower()][lang][j:j+1] or X[t.lower()][lang][:1]) for t in core]
                            if all(fs): reg(ph("".join(roman(f[0]) for f in fs)),i,e["canon"])
        s.byfirst=collections.defaultdict(list)
        for (c,n),l in s.by.items(): s.byfirst[c]+= l
    def lookup(s,k,single=True,nk=1,native=False):
        ok=lambda i: s.nt[i]==0 or s.nt[i]==nk
        okf=lambda i: ok(i) and i not in s.common
        """-> (entry_idx, score, rule) or None; high-confidence only"""
        if len(k)<PARAMS["minlen_exact"]: return None
        if k in s.k1:
            c={i for i in s.k1[k] if ok(i)}
            if len(c)==1: return next(iter(c)),100,"exact"
            return None   # ambiguous or span-length mismatch
        k2=ph2(k)
        if single and len(k)>=8:
            c=[i for i in s.k2.get(k2,()) if okf(i)]
            if len(c)==1 and (len(s.k2[k2])==1):
                kk=[x for x,i in s.byfirst.get(k[0],()) if i==c[0]]
                if any(fuzz.ratio(k,x)>=80 for x in kk): return c[0],97,"ph2"
        if single and len(k)>=PARAMS["minlen_fuzzy"]:
            sc=[]
            for kk,i in s.byfirst.get(k[0],()):
                if abs(len(kk)-len(k))<=2 and okf(i):
                    r=fuzz.ratio(k,kk)
                    if r>=(PARAMS["fuzzy"] if native else PARAMS["fuzzy_latin"]): sc.append((r,i))
            if sc:
                sc.sort(reverse=True)
                idx={i for r,i in sc if r>=sc[0][0]-0.01}
                if len(idx)==1 and (len(sc)==1 or sc[0][0]-next((r for r,i in sc if i!=sc[0][1]),0)>=PARAMS["margin"] or True):
                    other=[r for r,i in sc if i!=sc[0][1]]
                    if not other or sc[0][0]-max(other)>=PARAMS["margin"]: return sc[0][1],sc[0][0],"fuzzy"
        return None
_LEX=None
def lex():
    global _LEX
    if _LEX is None: _LEX=Lex()
    return _LEX
def norm_tokens(toks,lang=None,log=None):
    """greedy longest-span clinical normalisation. Latin spans already equal to canon are left. Returns new tokens."""
    Lx=lex(); out=[]; i=0; n=len(toks)
    P=[split_punct(t) for t in toks]
    while i<n:
        done=False
        for k in range(min(PARAMS["max_span"],n-i),0,-1):
            span=[P[j][1] for j in range(i,i+k)]
            if any(not w for w in span): continue
            if any(P[j][2] and j<i+k-1 for j in range(i,i+k)): continue   # punctuation inside span: do not join across
            if k==1 and (span[0].lower() in Lx.protect): continue
            rs=[LETTER[w.lower()] if (k>1 and len(w)==1 and w.lower() in LETTER and w.isascii()) else roman(w.lower()) for w in span]
            if not all(rs): continue
            # single-letter spans only for abbreviation letter spelling (C B C)
            if k>1 and all(len(w)==1 or w.isdigit() for w in span): pass
            elif k>1 and any(len(r)<2 for r in rs) : continue
            m=Lx.lookup(ph("".join(rs)),single=(k==1),nk=k,native=any(wscript(w)!="Latin" for w in span))
            if m is None: continue
            idx,score,rule=m; e=Lx.E[idx]
            if e["kind"]!="abbr" and len(e["canon"].split())==k and re.sub(r"[^a-z0-9]","","".join(span).lower())==re.sub(r"[^a-z0-9]","",e["canon"].lower()): continue   # case/spacing only: no-op for scoring
            sc0=wscript(span[0])
            if all(wscript(w)=="Latin" for w in span) and not all(len(w)==1 for w in span) and all(w.lower() in en_words() for w in span): continue   # real English words are never rewritten
            if sc0!="Latin" and rule!="exact" and any(w in native_protect() for w in span): continue            # frequent native-script words: only exact-key clinical hits
            if k==1 and wscript(span[0])=="Latin" and rule!="exact" and span[0].lower() in Lx.protect: continue
            out.append(P[i][0]+e["canon"]+P[i+k-1][2]); done=True
            if log is not None: log.append({"rule":"norm_"+rule,"src":" ".join(span),"dst":e["canon"],"kind":e["kind"],"score":score})
            i+=k; break
        if not done: out.append(toks[i]); i+=1
    return out
def apply(text,lang=None,seg_lang=None,lock=True,norm=True,log=None):
    toks=text.split()
    if lock: toks=lock_tokens(toks,lang,seg_lang,log)
    if norm: toks=norm_tokens(toks,lang,log)
    return " ".join(toks)
