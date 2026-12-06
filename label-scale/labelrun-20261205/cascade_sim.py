import sys,os,json,collections,itertools
sys.path.insert(0,os.path.expanduser("~/oc/fable/labelbake-20261204"))
import importlib.util
src=open("score.py").read().split("M={}")[0]
g={}; exec(src,g)
RES=g["RES"]; fulltext=g["fulltext"]; match=g["match"]
def idx(m): return {(r["item"],r["term"]):r for r in RES[m] if r["kind"]=="consult"}
H,N,C,A=idx("gemini-4-hydrogen"),idx("gemini-4-neon"),idx("gemini-4-carbon"),idx("gemini-4-argon")
keys=[k for k in H if k in N and k in C and k in A]
def yn(r): return r["spoken"]=="yes"
# reference: majority of carbon/neon/argon
REF={k:(yn(C[k])+yn(N[k])+yn(A[k]))>=2 for k in keys}
items=sorted({k[0] for k in keys})
def trig(item,which):
    ks=[k for k in keys if k[0]==item]; ft=fulltext(item); f=set()
    for k in ks:
        h=H[k]
        if h["spoken"]=="unsure": f.add("T1_unsure")
        if h["role"]=="decoy" and h["spoken"]=="yes": f.add("T2_canary")
        m=match(ft,[h["term"]]+h.get("aliases",[]))
        if h["spoken"]=="yes" and not m: f.add("T3a_yes_not_in_saaras")
        if h["spoken"]!="yes" and m and h["role"]!="decoy": f.add("T3b_no_but_in_saaras")
        if h.get("n_windows",1)>1: f.add("T4_long")
    return f&set(which)
def evaluate(which):
    esc={i for i in items if trig(i,which)}
    tp=fp=fn=tn=0; dec_yes=0
    for k in keys:
        lab=yn(N[k]) if k[0] in esc else yn(H[k])
        ref=REF[k]
        if H[k]["role"]=="decoy": dec_yes+=lab
        tp+=lab and ref; fp+=lab and not ref; fn+=(not lab) and ref; tn+=(not lab) and not ref
    p=tp/(tp+fp) if tp+fp else 0; r=tp/(tp+fn) if tp+fn else 0
    cost=len(items)*5.81+len(esc)*14.22
    return len(esc),p,r,dec_yes,cost/len(items)
print("ref yes",sum(REF.values()),"of",len(keys),"consults",len(items))
for i in items:
    pass
for name,w in [("hydrogen only",[]),("neon only",None),("T1",["T1_unsure"]),("T2",["T2_canary"]),("T3a",["T3a_yes_not_in_saaras"]),("T3b",["T3b_no_but_in_saaras"]),("T4",["T4_long"]),("T1+T2+T3b",["T1_unsure","T2_canary","T3b_no_but_in_saaras"]),("all",["T1_unsure","T2_canary","T3a_yes_not_in_saaras","T3b_no_but_in_saaras","T4_long"])]:
    if w is None:
        tp=sum(yn(N[k]) and REF[k] for k in keys); fp=sum(yn(N[k]) and not REF[k] for k in keys); fn=sum((not yn(N[k])) and REF[k] for k in keys)
        print(f"{name:14s} esc={len(items)}/{len(items)} P={tp/(tp+fp):.3f} R={tp/(tp+fn):.3f} cost/consult={5.81*0+14.22:.1f}"); continue
    e,p,r,d,c=evaluate(w); print(f"{name:14s} esc={e}/{len(items)} P={p:.3f} R={r:.3f} decoyYes={d} cost/consult={c:.1f}")
# per-trigger counts
cnt=collections.Counter(t for i in items for t in trig(i,["T1_unsure","T2_canary","T3a_yes_not_in_saaras","T3b_no_but_in_saaras","T4_long"]))
print(cnt)
