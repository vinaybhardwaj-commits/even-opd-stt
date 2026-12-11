# Round D data card

Source: the v0.6 manifest `full_prod_c3` on the eta-stt-data volume (read-only). Main split is 345.9 h: en 203.0, hi 67.0, kn 64.6, te 11.3.
Outputs are on the private Modal volume at `grokbot-round-d:/manifests/round-d/`. No audio or text is in git.

## D-a (built 11 Dec 2026, `data/build_round_d.py`)
| split | en h | hi h | kn h | te h | empty h | rows |
|---|---|---|---|---|---|---|
| main (unique) | 193.96 | 64.66 | 62.51 | 10.95 | 3.11 | 121,745 |
| main + te/kn ×1.5 duplicates | 193.96 | 64.66 | 94.01 | 16.39 | 3.11 | 134,639 |
| dev | 3.31 | 3.48 | 5.05 | 0.85 | 0.12 | 4,655 |
| ext (public Kannada; trainer ext_frac 0.12, cap 0.15) | – | – | 93.92 | – | – | 61,135 |
| synth (synth_frac 0.05) | 24.86 | 25.57 | 27.55 | 26.50 | – | 63,332 |

- **Re-cut:** 26,910 rows over 20 s became 53,065 segments; 65,872 rows of 20 s or less were kept. Maximum segment length is 20.0 s.
- **Drops:**
  - 299 rows with low alignment probability (mean < 0.05)
  - 1 row with no alignment
  - 5 Telugu rows written in Kannada script
  - 2.05 h dropped from main in total
- **Empty/filler:** 7,185 empty rows plus 127 natural filler rows make up 6.0% of main rows.
  - Empty rows come from word-free pauses of 1.5 s or more. Silero-silent ones are taken first; noise-only ones fill the rest.
- **Telugu:** 98.8% of Telugu-row Indic letters are in Telugu script.
- **Targets:** normalised with `serve/numfmt.py`.
- **Held-out overlap:** 0. The 60 held-out consult uids are excluded and all held-out consults are dated after training.
  - Not checked: patient-key overlap. Prod-scribe transcripts carry no patient key.

## D-b (label fusion, built 12 Dec 2026, `data/build_db.py` + `data/fuse_opus.py` + `data/concat_rows.py`)
No human labels anywhere. Source = the D-a rows (Saaras v4 aligned labels, 114,568 labelled source rows).
1. v0.6 C1 relabel of every source row (CT2 float16, greedy, cap 440, `data/v06_ct2_modal.py`, Modal A10G).
2. Agreement v4 vs v0.6 (romanised CER <= 0.15): 57,713 agree (kept as v4), 56,847 disagree (159.1 h).
3. Saaras **v3** (gateway, `data/relabel_v3.py`) on the disagreements, priority te > kn > hi > en, capped at INR 4,600 (spent INR 4,602.75);
   2,452 en rows got no v3 and are excluded. Why v3 and not v4: the base labels already are v4 and the agreement test is v4 vs v0.6, so a
   v4 rerun just reproduces the same label; v3 is the independent-ish third vote.
4. Vote on 54,395 rows: v4~v3 -> v4 text 7,360; v3~v0.6 -> v3 text 7,686; three-way split 39,349.
   Correlated-error check (shared vendor): rows where v4~v3 overruled v0.6 with a consult-hint term only v0.6 heard: 118/7,360 (1.6%)
   vs Saaras-only terms 323 -> no systematic override of a correct v0.6; the 118 were routed to Opus anyway.
5. Opus (Bedrock, `global.anthropic.claude-opus-4-6-v1`) fusion of the 3-way splits, anonymised + shuffled systems, consult hints as
   spelling context, batches of 10; te first, then kn, hi, en; cap USD 150 (spent 152.02; Indic rows ~USD 0.013 each). Fused 28,697:
   high 7,727, medium 15,405 kept; low 5,565 dropped; remaining ~10.8k splits (mostly en/hi tail) not fused -> dropped.
6. Build: agree 57,713 + voted 14,928 + Opus 23,132 source rows; dropped 18,787; empty-target rows kept 7,185; duplicates (#w2) expanded.
7. Long rows (Kannada deletion fix, 12 Dec): 12,317 concatenated rows of same-consult labelled segments (20-29.5 s effective audio,
   parts joined with <=2 s silence exactly as the trainer reads them, label <= 420 Whisper tokens): en 5,508 (39.3 h, en sub-sampled 0.3),
   hi 3,981 (27.5 h), kn 2,551 (17.2 h), te 277 (1.8 h); 2,540 skipped for token length. All short rows kept.
   Final main: 126,598 rows (en 202.4 h, kn 99.7 h, hi 76.5 h, te 17.2 h). ext (kn read speech) share lowered 0.12 -> 0.06.
Token density note (labels): Whisper tokens per audio second en 3.4, hi 11.1, kn 18.5, te 22.4 -> a 27.5 s kn/te window does not fit
the 448-position decoder; kn/te need ~15 s windows at decode.

## Results (12 Dec 2026)
See RESULTS.md. D-b ckpt_1500 (dev-selected) vs v0.6 at w15 + rp1.15: CER .2248 vs .2662 (WIN), kn .2836 vs .3289 (WIN), te WIN, en WIN, hi tie; halluc non-empty .15 vs .60, dose digits .906 vs .755 (WIN); dec loop tie. D-c (turbo student) ties v0.6 and is not recommended.
