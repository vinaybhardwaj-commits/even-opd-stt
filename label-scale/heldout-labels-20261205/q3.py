import sys,json,os; sys.dont_write_bytecode=True
sys.path.insert(0,"/home/eta/dev/eta-lab/studies/2026-09-24-surgery-30")
import mb
F=os.path.expanduser("~/oc/fable/")
need=json.load(open("need.json"))
c,r,t=mb.query("select table_name from information_schema.tables where table_name like $$individuals-prescriptions%$$ and (table_name ilike $$%diagnos%$$ or table_name ilike $$%surg%$$ or table_name ilike $$%proced%$$ or table_name ilike $$%complaint%$$ or table_name ilike $$%assess%$$) order by 1")
print([x[0] for x in r])
c,r,t=mb.query("select column_name from information_schema.columns where table_name=$$individuals-prescriptions$$ and (column_name ilike $$general_practitioner%$$) order by 1")
print([x[0] for x in r][:80])
