import sys; sys.argv=["x","none"]
exec(open("common.py").read())
import json,urllib.request
J=json.load(open("jobs.json")); tot=[0,0]
for k,v in J.items():
    if "_n_" not in k and "_c_" not in k: continue
    r=json.load(urllib.request.urlopen(urllib.request.Request("https://aiplatform.googleapis.com/v1/"+v["name"],headers={"Authorization":"Bearer "+token()}),timeout=60))
    cs=r.get("completionStats",{}); print(k,r.get("state")[10:],cs.get("successfulCount"),cs.get("failedCount"),cs.get("incompleteCount"))
