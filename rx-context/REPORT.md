# Doctor hint lists (CONTEXT-LISTS brief). Code: build_hints.py; numbers: stats.json. No SQL, no spend.
Served by Sonnet 5.5. Hint = doctor's drugs + tests prescribed in the 90 days strictly BEFORE the consult date (same-day dropped, so never the consult's own Rx), top 30 items by count, each with brand + generic forms. 3 decoys per consult: formulary brands (usage>0) the doctor never prescribed in any history we hold.
Mapping consult -> doctor/date: ~/eta-data/consult/clips/index.jsonl (6,438 consults; doctor_uid + ist_date), fallback hist-windows tsv (372), heldout tsv (2). Covers 99.9% of the sets below.
History: lexfix_doctor_day_{drugs,inv}.csv for 23 doctors (back to 2025-06). Doctors not in them (about 14 of 36 train doctors, ~5% of train consults) use SQL signed Rx since 2026-08-15 (partial history, UNVERIFIED completeness).
Sets: train = full_eval_b main+dev uids + pool_train (3,148 mapped); frozen = unified-v04/data/heldout_572.txt (579 uids in the file, despite the name; 0 mapped missing); fresh = fresh_heldout_v06.tsv (112, 110 mapped). Overlaps train/frozen/fresh: 0/0/0.
Coverage = share of each consult's own signed Rx terms (unique brand or generic forms, from work/sql/rxfix_meds_all.csv + rxfix_inv_all.csv) matched by any hint form. Only consults with a signed Rx in that SQL count (train 2,156, frozen 515, fresh 82).
| split | all | drugs | tests | top-10 doctors | rest |
|---|---|---|---|---|---|
| train | 70.5% (5315/7539) | 69.1% | 72.1% | 71.6% | 59.8% |
| frozen | 71.1% (1166/1639) | 73.7% | 67.1% | 73.8% | 64.7% |
| fresh | 73.2% (208/284) | 71.0% | 76.5% | 74.0% | 65.4% |
Median list length: 30 items in all three splits (the top-30 cap binds for most; brand+generic forms make about 40-60 strings per consult).
Consults with no hint (no history before date): train 42 (+2 with no doctor mapping), frozen 5, fresh 0 (+2 unmapped).
Reading: a 30-item doctor hint list already contains about 7 in 10 of what the doctor signs, a little less for the long tail of doctors (60-65%). The ceiling for the hint lever is therefore high, but it is a ceiling on availability, not on spoken terms: not every signed term is said aloud (the pilot saw 1 in 12 windows with a spoken hinted term). UNVERIFIED how much of the 70% is actually said.
Caveat: train and frozen coverage are similar, so the lists are not tuned to either split. The 23 doctors with long CSV history dominate; coverage for the fallback doctors (short SQL history) is not reported separately: UNVERIFIED.
Outputs: hints_train.jsonl (3,150 rows), hints_frozen.jsonl (579), hints_fresh.jsonl (112): {consult_uid, doctor_uid, date, hints[], hint_items[{kind,forms,n}], decoys[3]}.
