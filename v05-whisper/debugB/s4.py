import json,os,collections,re,csv
R='/home/eta/oc/fable/v05-20261206/recipe/out/modal/'
D={'A':R+'eval_v05A_best/ft_tx/','B':R+'eval_v05Beval_best/ft_tx/','J2':'/home/eta/oc/fable/unified-v04-20261206/out/modal/ft_tx/v04_whisper/'}
H={r['consult_uid']:r for r in csv.DictReader(open('/home/eta/oc/fable/unified-v04-20261206/data/heldout600.tsv'),delimiter='\t')}
NAT={'kn':(0xC80,0xD00),'hi':(0x900,0x980),'te':(0xC00,0xC80)}
ROM=set('maadi madi illa illi beku beda hogi banni iddeera nimge namge yenu enu hai nahi kya aap mujhe karo kijiye haan theek ledu undi cheyyandi andi kaadu sari ide alla gottilla'.split())
res={}
for k,d in D.items():
    g=collections.defaultdict(lambda:collections.Counter())
    for f in os.listdir(D['B']):
        u=f[:-5]; l=(H[u]['lang'] or 'none')[:2]
        if l not in NAT: continue
        lo,hi=NAT[l]
        for s in json.load(open(d+f))['segments']:
            t=s['text']; c=g[l]
            for ch in t:
                o=ord(ch)
                if lo<=o<hi: c['nat']+=1
                elif ch.isascii() and ch.isalpha(): c['lat']+=1
            ws=re.findall(r"[A-Za-z']+",t.lower()); c['latw']+=len(ws); c['rom']+=sum(w in ROM for w in ws); c['okay']+=sum(w=='okay' for w in ws)
            c['natwin']+= sum(lo<=ord(ch)<hi for ch in t)>0.5*max(1,len(t.replace(' ','')))
            c['latwin']+= sum(ch.isascii() and ch.isalpha() for ch in t)>0.5*max(1,len(t.replace(' ','')))
            c['win']+=1
    res[k]=g
for l in NAT:
    print('==',l)
    for k in D:
        c=res[k][l]; print('  %-3s nat chars %7d lat chars %7d lat-frac %.2f | windows mostly-native %4d mostly-latin %4d of %d | romanized-Indic words %5d okay %5d'%(k,c['nat'],c['lat'],c['lat']/(c['lat']+c['nat']),c['natwin'],c['latwin'],c['win'],c['rom'],c['okay']))
