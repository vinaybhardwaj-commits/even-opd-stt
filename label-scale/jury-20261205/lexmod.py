# lexicon + detection (jury-20261205)
import os,json,re,glob,collections
from rapidfuzz import fuzz,process
from wordfreq import zipf_frequency
ALLOW=set('ultrasound mri thyroid insulin cholesterol echo xray'.split())
def common(tok): return tok not in ALLOW and zipf_frequency(tok,'en')>=3.5
R=os.path.expanduser("~/oc/fable")
STOP=set("tablet tablets capsule capsules syrup cream gel drop drops oral nasal forte plus injection ointment spray sachet solution lotion strip other scan blood normal level levels profile test tests total serum report general review follow routine basic medications medicine medicines vitamin calcium sodium potassium carbonate chloride acid".split())
DENY=set('itching tiredness chewable constipation spasms spasm acidity bacteria pouch fungal tendo chole paraben vomiting nausea weakness swelling infection'.split())
SHORT={"mri","cbc","ecg","hba1c","tsh","usg","xray","ncv","emg","eeg","lft","kft","rft","ctscan","echo","tmt","pft","psa","ecg"}
def norm(s): return re.sub(r"\s+"," ",re.sub(r"[^a-z0-9 ]"," ",(s or "").lower())).strip()
def build():
    L={}   # word -> dict(canon,type)
    alias=collections.defaultdict(set)  # canon_norm -> alias norms
    def add(term,typ,aliases=()):
        n=norm(term)
        for a in aliases:
            a=norm(a)
            if len(a)>=5 and a not in STOP: alias[n].add(a)
        for w in n.split():
            if len(w)>=5 and w not in STOP and w not in DENY and w not in L: L[w]=dict(canon=n,type=typ)
        if n in SHORT: L[n]=dict(canon=n,type=typ)
    P=json.load(open(R+"/labelrun-v2-20261205/plan.json"))
    for e in P:
        for t in e["terms"]:
            if t["type"] in ("drug","test"): add(t["term"],t["type"],t["aliases"])
    for hp in (R+"/nextevent-v2-20261205/history.jsonl",R+"/nextevent-20261205/history.jsonl"):
        for l in open(hp):
            h=json.loads(l)
            for m in h.get("prior_medications",[]):
                for d in m.get("drugs",[]): add(d,"drug")
            for d in h.get("current_medications_120d",[]): add(d,"drug")
            for m in h.get("prior_tests",[]):
                for d in m.get("tests",[]): add(d,"test")
    for s in SHORT:
        L.setdefault(s,dict(canon=s,type="test"))
    return L,alias
_cache={}
def match(tok,L,words):
    if tok in _cache: return _cache[tok]
    r=None
    if tok in L: r=(tok,100)
    elif len(tok)>=5:
        best=process.extractOne(tok,words,scorer=fuzz.ratio,score_cutoff=84)
        if best:
            w=best[0]
            if w[0]==tok[0] and abs(len(w)-len(tok))<=3: r=(w,best[1])
    _cache[tok]=r; return r
def tokens(text): return re.findall(r"[a-z0-9]+",text.lower())
def detect(text,L,words,dfdrop=frozenset(),keep=frozenset()):
    """-> dict word-> (heard token, score)"""
    out={}
    for tok in tokens(text):
        if len(tok)<4 and tok not in SHORT: continue
        if common(tok) and tok not in keep: continue
        m=match(tok,L,words)
        if not m: continue
        if common(m[0]) and m[0] not in keep: continue
        w=m[0]
        if w in dfdrop and w not in keep: continue
        if w not in out or m[1]>out[w][1]: out[w]=(tok,m[1])
    return out
def equiv(a,b,alias):
    """candidate-word equivalence (brand~generic via plan aliases, fuzzy spelling)"""
    a,b=norm(a),norm(b)
    if not a or not b: return False
    if a==b or fuzz.ratio(a,b)>=84: return True
    if fuzz.token_set_ratio(a,b)>=90 and min(len(a),len(b))>=5: return True
    for x,y in ((a,b),(b,a)):
        al=alias.get(x,set())
        if y in al or any(fuzz.ratio(y,z)>=88 for z in al): return True
        if al & alias.get(y,set()): 
            if any(len(z)>=6 for z in al & alias.get(y,set())): return True
    return False
