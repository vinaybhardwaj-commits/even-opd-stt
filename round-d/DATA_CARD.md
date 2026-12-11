# Round D data card (phase 1)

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

## D-b (label fusion): NOT built. It stopped at the cost projection.
These figures are measured on 1,371 D-a rows (a random 300 plus 1,071 of the shortest rows):
- Saaras v4 vs v0.6 cap-440 (romanised CER ≤ 0.15) disagree on about 49% of rows and about 47% of hours. Across main that is about 150 h and about 54k windows.
- **v0.6 cap-440 relabel of all of main:** about 5–9× realtime on an A10G as measured, which comes to about $40–65 on Modal.
- **Saaras v3 relabel of the disagreement windows:** about 150 h × ₹30/h ≈ ₹4,500. The approved amount is ₹2–3k.
- **Opus fusion:** at about $0.007 per window, all disagreement windows cost about $380, which is over the $250 stop line. After a v3 majority vote the remainder is an estimated $150–200.
- Options:
  - (1) approve about ₹4.5k for v3 plus about $50 for the decode, then run Opus only on the 3-way disagreements, within $250;
  - (2) restrict fusion to kn/te/hi plus windows with clinical terms;
  - (3) loosen the agreement threshold.
