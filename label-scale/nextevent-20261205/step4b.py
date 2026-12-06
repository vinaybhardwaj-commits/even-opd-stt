import json,string
from nx import *
out=[]
for ch in string.ascii_lowercase+"0123456789":
    c,r,tr=mb.query("select lower(brand_name) b,lower(generic_name) g,count(*) n from \"individuals-prescriptions__medications\" where generic_name is not null and btrim(generic_name)<>$$$$ and brand_name is not null and lower(brand_name) like $$%s%%$$ group by 1,2 order by 3 desc limit 1900"%ch)
    out+= [dict(zip(c,x)) for x in r]
    if tr: print("trunc",ch)
json.dump(out,open(H+"brandmap_raw.json","w")); print(len(out))
