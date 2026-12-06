# Per-consult clinical-term stats + consult-level bootstrap CIs. Reuses term_metrics.py logic verbatim (exec up to its result loop).
import os,sys,random,json; sys.dont_write_bytecode=True
W=os.path.expanduser("~/oc/fable/sttft-v2-20261205/"); H=os.path.expanduser("~/oc/fable/heldout-labels-20261205/"); sys.path.insert(0,W+"scripts")
src=open(H+"term_metrics.py").read(); src=src[:src.index("res={}")]
g={"__file__":H+"term_metrics.py","__name__":"tm"}; exec(compile(src,"tm","exec"),g)
labs,found,W_,common,engines=g["labs"],g["found"],g["W_"],g["common"],g["engines"]
per={e:{} for e in engines}; types={}
for e in engines:
    for u in common:
        tp=pos=fi=neg=0; bt={}
        for r in labs[u]:
            if r["train_use"]=="positive":
                f=found(r["term"],W_[e][u],r["t_sec"]-20,r["t_sec"]+20)
                if f is None: continue
                pos+=1; tp+=f; a=bt.setdefault(r["type"],[0,0]); a[0]+=f; a[1]+=1
            elif r["train_use"] in("negative","negative_confirmed"):
                f=found(r["term"],W_[e][u]);
                if f is None: continue
                neg+=1; fi+=f
        per[e][u]=(tp,pos,fi,neg,bt)
def stat(e,us):
    tp=sum(per[e][u][0] for u in us); pos=sum(per[e][u][1] for u in us); fi=sum(per[e][u][2] for u in us); neg=sum(per[e][u][3] for u in us)
    return tp/max(1,pos), fi/max(1,neg)
rng=random.Random(7); B=2000; out={}
for e in engines:
    rec,fir=stat(e,common); bs=[]
    for _ in range(B):
        us=[rng.choice(common) for _ in common]; bs.append(stat(e,us))
    rs=sorted(x[0] for x in bs); fs=sorted(x[1] for x in bs)
    bt={}
    for u in common:
        for k,(a,b) in per[e][u][4].items(): t=bt.setdefault(k,[0,0]); t[0]+=a; t[1]+=b
    out[e]={"consults":len(common),"positives":sum(per[e][u][1] for u in common),"negatives":sum(per[e][u][3] for u in common),"recall":round(rec,4),"recall_ci":[round(rs[49],4),round(rs[1949],4)],"fir":round(fir,4),"fir_ci":[round(fs[49],4),round(fs[1949],4)],"by_type":{k:[v[0],v[1]] for k,v in bt.items()}}
# paired differences vs references
for ref in ("saaras","saaras_fill","mini_ctc_base","mini"):
    for e in ("ft_v2_nohint","ft_v2_hint"):
        if ref not in engines or e not in engines: continue
        d=[]; rng=random.Random(11)
        for _ in range(B):
            us=[rng.choice(common) for _ in common]; d.append(stat(e,us)[0]-stat(ref,us)[0])
        d.sort(); out.setdefault("diff",{})["%s-minus-%s"%(e,ref)]=[round(stat(e,common)[0]-stat(ref,common)[0],4),round(d[49],4),round(d[1949],4)]
json.dump(out,open(H+"term_boot.json","w"),indent=1); print(json.dumps(out,indent=1))
