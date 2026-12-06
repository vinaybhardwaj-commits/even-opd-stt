import sys; sys.dont_write_bytecode=True
sys.path.insert(0,"/home/eta/dev/eta-lab/studies/2026-09-24-surgery-30")
import mb
c,r,t=mb.query("select table_name, column_name from information_schema.columns where table_name like $$individuals-prescriptions%$$ and (column_name ilike $$%diagnos%$$ or column_name ilike $$%investig%$$ or column_name ilike $$%surgery%$$ or column_name ilike $$%procedure%$$ or column_name ilike $$%comorb%$$) order by 1,2")
for x in r: print(x)
