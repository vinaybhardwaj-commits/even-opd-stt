"""v0.3 pool: labeler/ = a private copy of the heldout-labels-20261205 labeller (wait() double-spend fix), pointed at this run. Hard cap INR 25000. Prefixes audio_v03/ and v03/ in gs://clinical-infra-eta-labels. Set name 'vp'.
Never writes to heldout-labels-20261205 / labelrun-v2 / sttft-v3 (read-only inputs)."""
import os,sys,json,shutil
sys.dont_write_bytecode=True
HOME=os.path.expanduser("~"); H=HOME+"/oc/fable/heldout-labels-20261205/"; LAB0=HOME+"/oc/fable/labelrun-v2-20261205/"; MY=HOME+"/oc/fable/v03-pool-20261206/"; L=MY+"labeler/"
os.makedirs(L,exist_ok=True)
def sub_copy(src,dst,subs):
    s=open(src).read()
    for a,b in subs:
        assert a in s,(src,a); s=s.replace(a,b)
    open(dst,"w").write(s)
OUTH="OUT=os.path.expanduser('~/oc/fable/heldout-labels-20261205')"; OUTN="OUT=os.path.expanduser('~/oc/fable/v03-pool-20261206/labeler')"
sub_copy(H+"common.py",L+"common.py",[(OUTH,OUTN),("CAP_INR=60000.0; SAFETY_INR=3000.0","CAP_INR=25000.0; SAFETY_INR=400.0      # v0.3 pool hard cap for ALL labelling (task cap INR 25000)"),("sys.path.insert(0,OUT+'/pylib')","sys.path.insert(0,HO+'/pylib')")])
s=open(L+"common.py").read(); s=s.replace("import os,sys,json,re,time,subprocess,urllib.request,urllib.error\n","import os,sys,json,re,time,subprocess,urllib.request,urllib.error\nHO=os.path.expanduser('~/oc/fable/heldout-labels-20261205')\n",1); open(L+"common.py","w").write(s)
sub_copy(H+"pipeline.py",L+"pipeline.py",[("sys.path.insert(0,os.path.expanduser('~/oc/fable/heldout-labels-20261205'))","sys.path.insert(0,os.path.expanduser('~/oc/fable/v03-pool-20261206/labeler'))"),("{BUCKET}/heldout/","{BUCKET}/v03/"),("eta-heldout-","eta-v03-")])
assert "heldout/" not in open(L+"pipeline.py").read().replace("heldout-labels","")
sub_copy(H+"runset.py",L+"runset.py",[(OUTH,OUTN)])
assert "startswith('JOB_STATE_SUCCEEDED')" in open(L+"runset.py").read(), "wait() fix missing"
shutil.copy(H+"prompt.txt",L+"prompt.txt"); shutil.copy(H+"prep_new.py",L+"prep_new.py")
sub_copy(L+"prep_new.py",L+"prep_new.py",[("sys.path.insert(0,os.path.expanduser('~/oc/fable/heldout-labels-20261205'))","sys.path.insert(0,os.path.expanduser('~/oc/fable/v03-pool-20261206/labeler'))"),("f'{BUCKET}/audio_h/","f'{BUCKET}/audio_v03/"),("plan=json.load(open(OUT+'/plan.json'))","plan=json.load(open(OUT+'/plan_new.json'))")])
assert "audio_h" not in open(L+"prep_new.py").read()
if not os.path.exists(L+"pylib"): os.symlink(H+"pylib",L+"pylib")
for f in ("stem_map.json","decoy_sources.json"): shutil.copy(LAB0+f,L+f)
U=json.load(open(MY+"data/universe.json")); pm=json.load(open(LAB0+"patient_map.json"))
for u,c in U.items(): pm.setdefault(u,c["patient_key"])
json.dump(pm,open(L+"patient_map.json","w"))
plan=json.load(open(LAB0+"plan.json")); pn=json.load(open(L+"plan_new.json")); json.dump(plan+pn,open(L+"plan.json","w"))
open(L+"jobs.json","w").write("{}")
print("labeler ready: plan_new",len(pn),"patient_map",len(pm))
