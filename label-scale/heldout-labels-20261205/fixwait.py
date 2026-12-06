s=open("runset.py").read()
old="""        if \x27JOB_STATE_SUCCEEDED\x27 in r or \x27JOB_STATE_PARTIALLY_SUCCEEDED\x27 in r: return True
        if any(x in r for x in (\x27JOB_STATE_FAILED\x27,\x27JOB_STATE_CANCELLED\x27,\x27JOB_STATE_EXPIRED\x27)): return False"""
new="""        # FIX (heldout copy): the running message embeds a states dict that can contain JOB_STATE_SUCCEEDED, so substring tests fired early; test the prefix only
        if r.strip().startswith(\x27JOB_STATE_SUCCEEDED\x27): return True
        if r.strip().startswith(\x27JOB_STATE_FAILED\x27): return False"""
assert old in s
open("runset.py","w").write(s.replace(old,new))
import json
J=json.load(open("jobs.json"))
for k in J:
    if "_h_" in k: J[k]["collected"]=False
json.dump(J,open("jobs.json","w"))
