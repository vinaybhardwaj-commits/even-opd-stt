import re
def norm(s): return re.sub(r"\s+"," ",re.sub(r"[^\w\s]"," ",(s or "").lower())).strip()
def lev(a,b):
    p=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        c=[i]
        for j,y in enumerate(b,1): c.append(min(p[j]+1,c[j-1]+1,p[j-1]+(x!=y)))
        p=c
    return p[-1]
def cer(ref,hyp):
    r=norm(ref).replace(" ",""); h=norm(hyp).replace(" ","")
    return lev(r,h)/max(1,len(r))
def wer(ref,hyp):
    r=norm(ref).split(); h=norm(hyp).split(); return lev(r,h)/max(1,len(r))
