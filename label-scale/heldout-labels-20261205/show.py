import json,sys
o=json.load(open(sys.argv[1] if len(sys.argv)>1 else "term_boot.json"))
print("| engine | consults | positives | recall [95% CI] | negatives | false-insertion [95% CI] | by_type pos(tp/n) |")
for e,r in o.items():
    if e=="diff": continue
    print("| %s | %d | %d | %.3f [%.3f-%.3f] | %d | %.3f [%.3f-%.3f] | %s |"%(e,r["consults"],r["positives"],r["recall"],*r["recall_ci"],r["negatives"],r["fir"],*r["fir_ci"],{k:v for k,v in r["by_type"].items()}))
for k,v in o["diff"].items(): print(k,"diff %.4f CI [%.4f, %.4f]"%tuple(v))
