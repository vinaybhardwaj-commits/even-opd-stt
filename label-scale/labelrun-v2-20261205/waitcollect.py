import sys,os,subprocess,time
OUT=os.path.expanduser('~/oc/fable/labelrun-v2-20261205'); S,st=sys.argv[1],sys.argv[2]
while True:
    r=subprocess.run(['python3','-B',OUT+'/pipeline.py','poll',S,st],capture_output=True,text=True,timeout=280,cwd=OUT).stdout
    print(time.strftime('%T'),r.strip()[:200],flush=True)
    if 'SUCCEEDED' in r: break
    if any(x in r for x in ('FAILED','CANCELLED','EXPIRED')): sys.exit(1)
    time.sleep(60)
print(subprocess.run(['python3','-B',OUT+'/pipeline.py','collect',S,st],capture_output=True,text=True,timeout=290,cwd=OUT).stdout)
