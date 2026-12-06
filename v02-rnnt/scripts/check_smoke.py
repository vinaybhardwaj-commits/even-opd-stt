import sys,json,glob,os
R={"kn":(0x0C80,0x0CFF),"hi":(0x0900,0x097F),"mr":(0x0900,0x097F),"te":(0x0C00,0x0C7F),"ta":(0x0B80,0x0BFF),"ml":(0x0D00,0x0D7F),"bn":(0x0980,0x09FF),"gu":(0x0A80,0x0AFF),"pa":(0x0A00,0x0A7F),"or":(0x0B00,0x0B7F)}
bad=0;n=0
for md in ("nohint","hint"):
    fs=glob.glob("%s/%s/*.json"%(sys.argv[1],md)); assert len(fs)==5,(md,len(fs))
    for f in fs:
        for s in json.load(open(f))["segments"]:
            if s.get("engine")!="indicconformer": continue
            n+=1; t=s["text"]; lo,hi=R.get(s["lang"],(0,0x10FFFF)); own=sum(1 for c in t if lo<=ord(c)<=hi); L=sum(1 for c in t if c.isalpha())
            print(md,s["lang"],len(t),"own/alpha %d/%d"%(own,L),t[:60])
            if not t.strip() or own<0.5*max(L,1): bad+=1
print("SMOKE_OK" if n>0 and bad==0 else "SMOKE_BAD %d of %d"%(bad,n))
