"""Generate Modal-side patched copies of v0.4 scripts (originals untouched). Adds time-based checkpoints (every CKPT_SEC, default 900 s) and a LIMIT for decode."""
import re,os
S=os.path.expanduser('~/oc/fable/unified-v04-20261206/scripts'); O=os.path.expanduser('~/oc/fable/modal-20261206/patches')
def rep(s,a,b):
    assert s.count(a)==1,(a[:50],s.count(a)); return s.replace(a,b)
w=open(S+'/train_whisper.py').read()
w=rep(w,"def save(d,extra=None):\n    M.save_pretrained(a.work+'/'+d); P.save_pretrained(a.work+'/'+d); json.dump(extra or {},open(a.work+'/%s/state.json'%d,'w'))",
"""def save(d,extra=None):
    M.save_pretrained(a.work+'/'+d); P.save_pretrained(a.work+'/'+d); json.dump(extra or {},open(a.work+'/%s/state.json'%d,'w'))
import shutil
CKPT_SEC=float(os.environ.get('CKPT_SEC','900')); LASTSAVE=time.time()
def save_last_atomic(extra):
    save('last_tmp',extra); shutil.rmtree(a.work+'/last',ignore_errors=True); os.rename(a.work+'/last_tmp',a.work+'/last')""")
w=rep(w,"            if stopped(): log('STOP file: finishing'); stop=True\n",
"""            if stopped(): log('STOP file: finishing'); stop=True
            if time.time()-LASTSAVE>CKPT_SEC and not (step%EV==0 or step>=total or stop): save_last_atomic({'step':step,'best':best,'epoch':ep,'micro':micro}); LASTSAVE=time.time(); log('TIMED last/ saved at step %d'%step)
""")
w=rep(w,"                save('last',{'step':step,'best':best,'epoch':ep,'micro':micro})   # after the best update","                save_last_atomic({'step':step,'best':best,'epoch':ep,'micro':micro}); LASTSAVE=time.time()   # after the best update")
open(O+'/train_whisper_m.py','w').write(w)
c=open(S+'/train_conformer.py').read()
c=rep(c,"            if stopped(): log('STOP file: finishing'); stop=True\n",
"""            if stopped(): log('STOP file: finishing'); stop=True
            if time.time()-LASTSAVE>CKPT_SEC and not (step%EV==0 or step>=total or stop): torch.save({'model':model.state_dict(),'opt':opt.state_dict(),'step':step,'best':best,'epoch':ep,'micro':micro},a.work+'/ckpt/last.pt.tmp'); os.replace(a.work+'/ckpt/last.pt.tmp',a.work+'/ckpt/last.pt'); LASTSAVE=time.time(); log('TIMED last.pt saved at step %d'%step)
""")
c=rep(c,"model.train(); t0=time.time(); stop=False; LS=[]","CKPT_SEC=float(os.environ.get('CKPT_SEC','900')); LASTSAVE=time.time()\nmodel.train(); t0=time.time(); stop=False; LS=[]")
c=rep(c,"os.replace(a.work+'/ckpt/last.pt.tmp',a.work+'/ckpt/last.pt')   # after the best update","os.replace(a.work+'/ckpt/last.pt.tmp',a.work+'/ckpt/last.pt'); LASTSAVE=time.time()   # after the best update")
open(O+'/train_conformer_m.py','w').write(c)
d=open(S+'/decode_heldout.py').read()
d=rep(d,"uids=[l.strip() for l in open('data/heldout_572.txt') if l.strip()]","uids=[l.strip() for l in open('data/heldout_572.txt') if l.strip()]\nuids=uids[:int(os.environ.get('LIMIT','0')) or None]")
open(O+'/decode_heldout_m.py','w').write(d)
print('patches ok')
