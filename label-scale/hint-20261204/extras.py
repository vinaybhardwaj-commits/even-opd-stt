"""8-ish extra consults: drug brand names written in plan_of_management free text (individuals-prescriptions, jsonb). Read-only SELECTs via the studies mb.py (Metabase DB 13). Patient text stays on t4; only matched drug tokens are kept.
Output extras.json: {uid: {"hint_true": [...tokens], "brands": [...]}}. Token = brand_name word (>=5 letters, not an English dictionary word) of the medicines table found in the plan text; generic names of the same medicine rows added."""
import sys, os, re, json
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.expanduser("~/dev/eta-lab/studies/2026-09-24-surgery-30"))
import mb
WORK = os.path.expanduser("~/oc/fable/hint-20261204")
uids = [l.strip() for l in open(os.path.expanduser("~/oc/fable/rxgap-20261203/uids48.txt")) if l.strip()]
inl = ",".join("'%s'" % u for u in uids)
cols, rows, _ = mb.query(f"""select p.consult_uid, e.value ->> 'management_plan' as mp from "individuals-prescriptions" p, jsonb_array_elements(p.general_practitioner_prescription__plan_of_management) e where p.consult_uid in ({inl})""")
plans = {}
for u, mp in rows:
    plans.setdefault(u, []).append(mp or "")
eng = set()
for l in open("/usr/share/pocketsphinx/model/en-us/cmudict-en-us.dict"):
    eng.add(l.split()[0].split("(")[0].lower())
tok = lambda s: [t.lower() for t in re.findall(r"[A-Za-z]+", s or "") if len(t) >= 5]
ALLOW_ENGLISH = {"candid"}      # brand named in rxgap REPORT.md that is also an English word; every other English-dictionary word is excluded
allw = set()
for ps in plans.values():
    for p in ps: allw.update(t for t in tok(p) if t not in eng or t in ALLOW_ENGLISH)
print("candidate non-English words", len(allw))
inw = ",".join("'%s'" % w for w in sorted(allw))
cols, med, tr = mb.query(f"""select lower(regexp_replace(split_part(brand_name, ' ', 1), '[^A-Za-z]', '', 'g')) as b, generic_name from medicines
 where lower(regexp_replace(split_part(brand_name, ' ', 1), '[^A-Za-z]', '', 'g')) in ({inw})""")
print("brand rows matched", len(med), "truncated", tr)
brand2gen = {}
for bn, g in med: brand2gen.setdefault(bn, set()).update(tok(g))
words_by = {}
for u, ps in plans.items():
    w = set()
    for p in ps: w.update(tok(p))
    for t in w:
        if t in brand2gen: words_by.setdefault(u, {})[t] = brand2gen[t]
out = {}
for u, d in words_by.items():
    br = sorted(d); gens = sorted({g for v in d.values() for g in v} - set(br))
    out[u] = {"brands": br, "hint_true": br}     # brand words only: the union of generics over every product sharing a first word is too loose to use as a hint
json.dump(out, open(WORK + "/extras.json", "w"), indent=1)
print("extra consults with brand names", len(out), "brand tokens", sorted({b for v in out.values() for b in v["brands"]}))
