import os,sys,json,re,hashlib,collections,datetime
sys.path.insert(0,os.path.expanduser("~/dev/eta-lab/studies/2026-09-24-surgery-30"))
import mb
H=os.path.expanduser("~/oc/fable/nextevent-20261205/")
LAB=os.path.expanduser("~/oc/fable/labelrun-v2-20261205/")
def q(sql):
    c,r,tr=mb.query(sql)
    assert not tr,"truncated"
    return [dict(zip(c,x)) for x in r]
def qin(tmpl,ids,n=300):
    out=[]
    def run(chunk):
        IN=",".join("$$%s$$"%x.replace("$","") for x in chunk)
        c,r,tr=mb.query(tmpl%IN)
        if tr and len(chunk)>1:
            h=len(chunk)//2; run(chunk[:h]); run(chunk[h:]); return
        assert not tr,"truncated single id"
        out.extend(dict(zip(c,x)) for x in r)
    for i in range(0,len(ids),n): run(ids[i:i+n])
    return out
def pkey(uid): return hashlib.sha256(uid.encode()).hexdigest()[:12]
def norm(s): return re.sub(r"\s+"," ",re.sub(r"[^a-z0-9 +]"," ",(s or "").lower())).strip()
