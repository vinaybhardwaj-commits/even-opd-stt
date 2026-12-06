import json,re,os,collections
from rapidfuzz import fuzz
W=os.path.expanduser("~/oc/fable/sttft-v2-20261205/")
print(open(W+"data/merge_report.json").read())
cache={}
for l in open(W+"data/xlit_cache.jsonl"): r=json.loads(l); cache[(r["w"],r["lang"])]=r["out"]
LAT=re.compile(r"[A-Za-z]+")
def xl(w,lang): return cache.get((w.lower(),lang))
def norm_lat(x): return re.sub(r"[^a-z]","",x.lower())
def mk(pat):
    def tkey(t,lang):
        n=norm_lat(t)
        if n and LAT.fullmatch(re.sub(r"[^A-Za-z]","",t)): return xl(n,lang) or n
        return re.sub(pat,"",t)
    return tkey
def align(a,b,lang,tkey):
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
old=mk(r"[^\w]"); new=mk(r"[^\wऀ-ൿ]")
st=collections.Counter(); ex=[]
# how often does the old strip change a native token at all (training-text scale)
for l in open(W+"data/window_decisions.jsonl"):
    d=json.loads(l); st["windows"]+=1
    for t in d["saaras"].split():
        if not re.search(r"[A-Za-z]",t): st["sa_native_tok"]+=1; st["sa_native_tok_stripped_differs"]+= (re.sub(r"[^\w]","",t)!=re.sub(r"[^\wऀ-ൿ]","",t))
    if not d.get("f14_dropped"): continue
    st["f14_windows"]+=1; st["f14_mode_"+str(d.get("mode"))]+=1
    ntk=d["neon"].split(); sw=d["saaras"].split(); drop=set(d["f14_dropped"])
    badi=[i for i,x in enumerate(ntk) if norm_lat(x) in drop and LAT.fullmatch(re.sub(r"[^A-Za-z]","",x) or "1")]
    st["f14_tokens"]+=len(badi)
    a0=align(ntk,sw,d["lang"],old); a1=align(ntk,sw,d["lang"],new)
    diff=[i for i in badi if a0[i]!=a1[i]]
    st["f14_tokens_diff"]+=len(diff); st["f14_windows_diff"]+=bool(diff)
    if diff and d.get("mode")=="replace": st["f14_windows_diff_in_train_replace"]+=1; st["f14_tokens_diff_replace"]+=len(diff)
    for i in diff[:1]:
        if len(ex)<6: ex.append((d["lang"],ntk[i],a0[i],a1[i]))
print(dict(st))
for e in ex: print(e)
