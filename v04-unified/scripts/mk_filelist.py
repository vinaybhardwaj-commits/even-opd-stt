import json,os,csv,sys,glob
H=os.path.expanduser('~'); D=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
F=os.path.expanduser('~/oc/fable')
files=set(); miss=0
for fn in ('train','dev'):
    for l in open(D+'/data/%s.jsonl'%fn):
        for p in json.loads(l)['parts']:
            if os.path.exists(p['path']): files.add(p['path'])
            else: miss+=1
keep=[u for u in open(D+'/data/heldout_572.txt').read().split()]
for u in keep:
    p=D+'/data/heldout_audio/%s.flac'%u
    if os.path.exists(p): files.add(p)
print('heldout audio present',sum(os.path.exists(D+'/data/heldout_audio/%s.flac'%u) for u in keep),'of',len(keep))
open(D+'/state/files.txt','w').write('\n'.join(os.path.relpath(f,H) for f in sorted(files))+'\n')
print('FILES',len(files),'missing_parts',miss,'heldout_consults_with_audio',len(keep))
