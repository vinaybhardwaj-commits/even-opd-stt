import json,sys
a,b=int(sys.argv[1]),int(sys.argv[2]); items=json.load(open("cal_items.json"))
for it in items[a:b]:
    print("%s %s [%s] heard=%s al=%s"%(it["id"],it["term"][:40],it["type"],it["heard_as"][:25],",".join(x for x in it["aliases"] if x!=it["term"].lower())[:50]))
    for sc,i,k,o,r in it["cands"][:3]: print("    %d  %s  <%s>"%(sc,o[:60],r[:40]))
