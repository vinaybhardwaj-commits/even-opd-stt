import json,glob,os
R=os.path.expanduser('~/eta-data/prod-scribe-clips/vZmEPseTKP3vS3DrZzrv/')
m={};miss=0
for f in sorted(glob.glob(R+'*/prescriptions/*.prescription.json')):
    stem=os.path.basename(f).replace('.prescription.json','');day=f.split('/')[-3]
    t=R+day+'/'+stem+'.transcript.json'
    if not os.path.exists(t): miss+=1;continue
    d=json.load(open(t));m[stem]=(d['consult_uid'],day)
json.dump(m,open('stem_map.json','w'))
print(len(m),miss,len({v[0] for v in m.values()}))
print(','.join("'%s'"%c for c in sorted({v[0] for v in m.values()})))
