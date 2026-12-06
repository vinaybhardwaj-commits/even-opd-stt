import json,os,sys,subprocess,collections,csv
from concurrent.futures import ThreadPoolExecutor
import jl
R=os.path.expanduser("~/oc/fable"); W=jl.W
LIMIT=int(sys.argv[1]) if len(sys.argv)>1 else 10**9
spans=[json.loads(l) for l in open(W+"/spans.jsonl")][:LIMIT]
PLAN={e["consult_uid"]:e for e in json.load(open(R+"/labelrun-v2-20261205/plan.json"))}
HO={r["consult_uid"]:r for r in csv.DictReader(open(R+"/nextevent-v2-20261205/heldout600.tsv"),delimiter="\t")}
os.makedirs(W+"/audio",exist_ok=True); os.makedirs(W+"/tmp",exist_ok=True)
ITEMS={}
for st in ["pilot","prod"]+[f"o{i}" for i in range(1,13)]:
    try:
        for it in json.load(open(R+f"/labelrun-v2-20261205/items_{st}.json"))["items"]: ITEMS[(st,it["id"])]=it
    except Exception: pass
def inv(tmap,t):
    for cs,ce,os_ in tmap:
        if os_<=t<os_+(ce-cs): return cs+(t-os_)
    nxt=[cs for cs,ce,os_ in tmap if os_>t]
    return min(nxt) if nxt else tmap[-1][1]
def cut_label(s):
    it=ITEMS[(s["set"],s["item"])]; c=inv(it["tmap"],s["t0"]+8)
    w=None
    for i,x in enumerate(it["windows"]):
        if x["cstart"]<=c<=x["cend"]: w=(i,x); break
    if w is None: raise KeyError("no window")
    i,x=w; dst=f"{W}/tmp/{s['item']}_{s['set']}_w{i}.mp3"
    if not os.path.exists(dst) or os.path.getsize(dst)<1000:
        subprocess.run([jl.GC,"storage","cp",x["uri"],dst,"--project="+jl.PROJECT],env=jl.ENV,capture_output=True,timeout=200)
    t0=max(0,c-8-x["cstart"]); dur=min(19.0,x["cend"]-x["cstart"]-t0)
    jl.clip_mp3(dst,t0,dur,f"{W}/audio/{s['span_id']}.mp3")
byc=collections.OrderedDict()
for s in spans:
    if not os.path.exists(f"{W}/audio/{s['span_id']}.mp3"): byc.setdefault(s["consult_uid"],[]).append(s)
print("consults to fetch",len(byc),"spans",sum(len(v) for v in byc.values()),flush=True)
def src_of(u):
    e=PLAN.get(u)
    if e:
        a=e["audio"]
        if a["kind"]=="webm": return a["path"],None
        loc=os.path.expanduser("~/eta-data/consult/clips/")+a["path"]+"/consult.flac"
        return (loc if os.path.exists(loc) else None),f"consult-clips/{a['path']}"
    r=HO[u]; p=r["audio_path"].split(" (")[0].replace("~",os.path.expanduser("~"))
    pref=p.split("consult/clips/")[1].rsplit("/consult.flac",1)[0]
    return (p if os.path.exists(p) else None),f"consult-clips/{pref}"
def work(item):
    u,ss=item
    try:
        for s in [x for x in ss if x["kind"]=="label"]:
            try: cut_label(s)
            except Exception as e: print("label cut fail",s["span_id"],repr(e)[:80],flush=True)
        ss=[x for x in ss if x["kind"]!="label"]
        if not ss: return u,1,"ok"
        loc,pref=src_of(u); tmp=None
        if loc is None:
            tmp=f"{W}/tmp/{u}.flac"
            if not (os.path.exists(tmp) and os.path.getsize(tmp)>1000):
                for k in range(3):
                    subprocess.run(["bash","-c",f"source ~/oc/fable/stt17-20261202/r2audio.sh; rclone copyto ea:eta-audio/{pref}/consult.flac {tmp} >/dev/null 2>&1"],timeout=600)
                    if os.path.exists(tmp) and os.path.getsize(tmp)>1000: break
            loc=tmp
        if not os.path.exists(loc): return u,0,"nofile"
        n=0
        for s in ss:
            t0=max(0,s["t0"]); dur=min(20.0,max(6.0,s["t1"]-t0))
            b=jl.clip_mp3(loc,t0,dur,f"{W}/audio/{s['span_id']}.mp3"); n+=1
        if tmp and os.path.exists(tmp): os.remove(tmp)
        return u,n,"ok"
    except Exception as e: return u,0,repr(e)[:100]
done=0;bad=0
with ThreadPoolExecutor(4) as ex:
    for u,n,st in ex.map(work,list(byc.items())):
        done+=1; bad+=(st!="ok")
        if done%20==0 or st!="ok": print(done,u[:8],n,st,flush=True)
print("done",done,"bad",bad)
