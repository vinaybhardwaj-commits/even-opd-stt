import sys,os,json,collections,re
sys.path.insert(0,os.path.expanduser("~/oc/fable/termmetrics-v2-20261206/")); sys.dont_write_bytecode=True
from tm2 import *
H={r["consult_uid"]:r for r in tsv(NV2+"heldout600.tsv")}
rows=json.load(open("rows_kn.json")); P=[r for r in rows if r["kind"]=="pos"]
lab={}
for l in open(FABLE+"heldout-labels-20261205/merged_labels.jsonl"):
    r=json.loads(l); lab[(r["consult_uid"],r["term"],r.get("t_sec"))]=r
def scripts(t):
    c=collections.Counter(block(ch) or "Latin" if ch.isalpha() else None for ch in t if ch.isalpha()); return c
ENG=["saaras_fill","ft_v2_nohint","ft_v2_hint"]
W={}
out=[];cnt={e:collections.Counter() for e in ENG}; ex=collections.defaultdict(lambda:collections.defaultdict(list))
for r in P:
    u=r["uid"]; L=lab[(u,r["term"],r["t"])]; V=variants(L,True,True); lo,hi=r["t"]-20,r["t"]+20
    isabbr=bool(re.fullmatch(r"[A-Za-z0-9 ]{1,6}",(r["heard_as"] or r["term"]).strip())) or any(x in r["term"].lower() for x in ("hba1c","cbc","fsh","lh ","ppbs","b12","tsh","lft","kft","ecg","usg","hb"))
    d=dict(uid=u,type=r["type"],term=r["term"],abbr=isabbr)
    for e in ENG:
        if (u,e) not in W: W[(u,e)]=Words(load_words(e,u,H))
        wd=W[(u,e)]; x=r[e]
        if x["m"]: c="heard-correct"
        elif x["nw"]==0: c="missing:no-words-in-window"
        else:
            sc=scripts(x["txt"]); tot=sum(sc.values()) or 1
            other=1-(sc.get("Kannada",0)+sc.get("Latin",0))/tot
            best=loose_cands(V,wd,lo,hi,top=1); b=best[0][0] if best else 0
            if other>=0.5: c="wrong-script-window(non-Kannada/Latin)"
            elif b>=80 and len(best[0][4])>=6: c="wrong-word:near-miss-spelling"
            elif isabbr: c="wrong-word:abbrev/spelled-letters"
            elif r["type"]=="drug": c="wrong-word:drug-brand-lost"
            elif r["type"]=="test": c="wrong-word:test-name-lost"
            else: c="wrong-word:dx/proc-lost"
            d[e+"_best"]=(b,best[0][3] if best else "")
        d[e]=c; cnt[e][c]+=1
    out.append(d)
json.dump(out,open("cls_local.json","w"),ensure_ascii=False)
for e in ENG: print(e,sum(cnt[e].values()));[print("  ",k,v) for k,v in cnt[e].most_common()]
# cross
print("saaras wins where ours (nohint) misses:",sum(1 for d in out if d["saaras_fill"]=="heard-correct" and d["ft_v2_nohint"]!="heard-correct"))
print("ours wins where saaras misses:",sum(1 for d in out if d["saaras_fill"]!="heard-correct" and d["ft_v2_nohint"]=="heard-correct"))
print("by type hit (saaras/nohint/hint):")
for t in ("drug","test","dx","proc"):
    q=[d for d in out if d["type"]==t]; print(t,len(q),[sum(d[e]=="heard-correct" for d in q) for e in ENG])
# cross cause among ours-miss vs saaras
cc=collections.Counter((d["ft_v2_nohint"],d["saaras_fill"]=="heard-correct") for d in out if d["ft_v2_nohint"]!="heard-correct")
for k,v in sorted(cc.items()): print(k,v)
# script mix per consult
sc=collections.Counter()
for u in {r["uid"] for r in P}:
    segs=json.load(open(engine_path("ft_v2_nohint",u,H)))["segments"]; t=" ".join(s["text"] for s in segs); c=scripts(t); tot=sum(c.values()) or 1
    sc["nonKnLatin>20%" if 1-(c.get("Kannada",0)+c.get("Latin",0))/tot>.2 else "ok"]+=1
print("consults w/ >20% other-script in our decode:",sc)
