import jl,json,time
gw=jl.gateway()
d=json.load(open("/home/eta/oc/fable/nextevent-20261205/mini_tx/00cjn7i80m6o9mpjmmarficg9g.json"))
segs=[s for s in d["segments"] if s["lang"]!="en"]
print(len(segs),[len(s["text"]) for s in segs][:5])
t=segs[0]["text"]
for src in ("kn-IN","auto","unknown"):
    try:
        t0=time.time(); r=gw.call("POST","/transliterate",{"input":t,"source_language_code":src,"target_language_code":"en-IN"},tries=1); print(src,round(time.time()-t0,2),r.get("transliterated_text"),r.get("source_language_code"))
    except Exception as e: print(src,"ERR",str(e)[:150])
big=" ".join(s["text"] for s in segs[:4]); print(len(big))
try:
    r=gw.call("POST","/transliterate",{"input":big,"source_language_code":"kn-IN","target_language_code":"en-IN"},tries=1); print(r.get("transliterated_text")[:300])
except Exception as e: print("big ERR",str(e)[:200])
