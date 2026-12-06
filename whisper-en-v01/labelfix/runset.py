# usage: runset.py SET   -> drives h+n (parallel), retries missing windows (max 3 attempts), then Carbon on disagreements. Idempotent/resumable.
import sys,os,subprocess,time,json
OUT=os.path.expanduser('~/oc/fable/whisperft-20261206/labelfix'); S=sys.argv[1]
def pl(*a):
    r=subprocess.run(['python3','-B',OUT+'/pipeline.py']+list(a),capture_output=True,text=True,timeout=280,cwd=OUT)
    print(' '.join(a),'->',(r.stdout+r.stderr).strip()[-400:],flush=True); return r
def need(st):
    r=subprocess.run(['python3','-B',OUT+'/pipeline.py','need',S],capture_output=True,text=True,timeout=280,cwd=OUT)
    for l in r.stdout.splitlines():
        p=l.split()
        if p[0]==st: return int(p[3])
    return -1
def wait(st):
    while True:
        r=subprocess.run(['python3','-B',OUT+'/pipeline.py','poll',S,st],capture_output=True,text=True,timeout=280,cwd=OUT).stdout
        print(time.strftime('%T'),S,st,r.strip()[:200],flush=True)
        # FIX (heldout copy): the running message embeds a states dict that can contain JOB_STATE_SUCCEEDED, so substring tests fired early; test the prefix only
        if r.strip().startswith('JOB_STATE_SUCCEEDED'): return True
        if r.strip().startswith('JOB_STATE_FAILED'): return False
        time.sleep(90)
def pending(st):
    J=json.load(open(OUT+'/jobs.json')) if os.path.exists(OUT+'/jobs.json') else {}
    ks=[k for k in J if k.startswith(f'{S}_{st}_')]
    if not ks: return False
    last=max(int(k.split('_')[2].split('.')[0]) for k in ks)
    return any(not J[k].get('collected') for k in ks if int(k.split('_')[2].split('.')[0])==last)
def stage(sts):
    for attempt in range(3):
        todo=[st for st in sts if need(st)>0]
        if not todo: return True
        for st in todo:
            if pending(st): print('resume: uncollected jobs exist for',S,st,flush=True); continue
            r=pl('mkreq',S,st)
            if 'CAP GUARD' in r.stdout+r.stderr: sys.exit('cap guard stop')
            r=pl('submit',S,st,'global')
        for st in todo:
            if wait(st): pl('collect',S,st)
            else: print('job failed',S,st,flush=True)
    return all(need(st)==0 for st in sts)
ok=stage(['h','n'])
print('h,n done',ok,flush=True)
if ok or True:
    ok2=stage(['c'])
    print('c done',ok2,flush=True)
print('SET DONE',S,flush=True)
