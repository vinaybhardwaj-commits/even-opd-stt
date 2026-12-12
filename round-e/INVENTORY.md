# Round E audio inventory (12 Dec 2026)

No audio or transcript text in git. Hours are raw consult-audio hours unless noted.

## Even's own consult audio
| Source | Consults | Raw hours | In Round D? | Notes |
|---|---|---|---|---|
| R2 `eta-audio/consult-clips/<date>/<room>/<uid>/consult.flac` (ETA room recorder, 9 Sep - 2 Dec) | 5,126 | ~1,300 (sampled: used 17 min/consult, unused 12.5 min) | 3,328 used / 1,798 unused | unused are mostly Sep (1,058) and Oct (434); 65% of the unused sample are quality `pqm` windows (short/partial consults), 13% `clean` |
| - of which used by Round D | 3,328 | ~940 raw -> 346 h labelled speech segments (en 203, hi 67, kn 64.6, te 11.3) | yes | the other ~600 h of these consults is silence, cross-talk, or rows dropped as low-confidence (18,787 D-b rows) |
| - of which never used | 1,798 | ~375 | no | language unknown until labelled; at Round D's mix ~60% en / 19% hi / 18% kn / 3% te |
| Prod Scribe bucket `gs://even-prod-scribe-clips` (mirror t4 `~/eta-data/prod-scribe-clips`, Nov-Dec) | 848 | 192 | 228 used | 616 unused consults = 136.7 h: en 77.1, hi 29.0, kn 28.4, te 3.4 (dominant language); includes the 60 frozen held-out consults (must stay excluded) |
| t4 `~/eta-data/consult/clips` (28 Nov - 9 Dec local copy) | 346 | 118.5 | 240 | overlaps R2 / prod-scribe; 16 h of Dec not yet anywhere else |
| Cold archive (Mini Time Machine `cold/eta-lab/gcp-archive`, 42 GB) | - | 0 consult audio | - | old GCP L4 box home dirs (models, caches); no consult audio found |
| Teleconsults (`eta-stt-data:/home/oc/fable/teleconsult-20261207`) | not counted | - | no | telephone-band; candidate for E2 robustness only |

**Unused Even audio available for panel labelling: ~510 h raw (~1,800 R2 + ~600 prod-scribe consults), roughly 250-300 h of speech.**
Plus the ~346 h Round D segments, which need relabelling by the new panel (their labels are Saaras-anchored).
Telugu is the hard limit: Even has only ~11 h used + ~3-10 h unused Telugu. Telugu must come from public data.

## Public human-transcribed corpora
| Corpus | Langs (h, approx.) | Licence | Style | OPD relevance | Access |
|---|---|---|---|---|---|
| IndicVoices (AI4Bharat 2024) | hi, kn, te each ~300-600 h transcribed (22 langs, ~7.3k h released) | CC-BY-4.0 | extempore + conversational + read, phone/field noise, natural code-mixing | **high** (closest to OPD speech) | HF gated (auto-approve; needs a one-time "agree" click on Vinay's HF account) |
| Kathbath + Kathbath-noisy | hi ~150, kn ~165, te ~140 (12 langs, 1,684 h) | CC-BY-4.0 | read sentences, phone mics, noisy test variant | medium (read, but real phones and Indian speakers) | public Vistaar zips (pulled noisy test) |
| Shrutilipi | hi ~1,600, kn ~450, te ~? (AIR news, 6.4k h) | CC-BY-4.0 | broadcast, weakly aligned | low-medium (vocabulary, weak labels) | HF gated (auto) |
| Spring-INX (IIT Madras) | hi, kn, te, Indian en, ~2k h total | CC-BY-4.0 | read + extempore | medium | public download |
| IndicVoices-R | 1,704 h (TTS-grade subset of IndicVoices) | CC-BY-4.0 | clean studio-like | low | HF gated (auto) |
| Lahaja | hi 12.5 h test, 132 speakers, many accents | CC-BY-4.0 | read + extempore | medium (test yardstick) | HF gated (auto) |
| Svarah | Indian English 9.6 h test, 117 speakers, incl. health domain | CC-BY-4.0 | read + extempore | **high for en test** | HF gated (auto) |
| MUCS 2021 | hi-en and bn-en code-switch ~90 h each; monolingual hi/te etc. | CC-BY-SA-4.0 (check) | lectures (code-switch), read | medium (code-switch) | public Vistaar zip (pulled) |
| Eka Medical ASR eval (ekacare) | Indian medical English 3,619 utts, Hindi 320 | MIT | doctor dictation + conversation, drug/entity tags | **high (medical, has entity lists)** | public HF (pulled) |
| FLEURS | ~10 h per lang (hi, kn, te; en_us) | CC-BY-4.0 | read Wikipedia | low (clean read) | already on eta-stt-data (copied 40/lang) |
| Common Voice | hi ~20 h, kn/te small | CC0 | read | low | public |
| Gramvaani | hi telephone 100 h labelled | open (research) | rural phone | low-medium | public Vistaar zip |

Recommendation: E1 pulls IndicVoices hi/kn/te (biggest relevant win, esp. Telugu), Kathbath train te/kn (more Telugu), Svarah + Lahaja + Eka as **test-only** yardsticks,
MUCS hi-en code-switch train. Skip IndicVoices-R, Common Voice, Shrutilipi (weak labels) unless Telugu is still short.
Public labels are human transcripts (allowed); they are still re-scored by the panel to drop bad rows. **Blocker:** the AI4Bharat HF datasets need Vinay to click "agree" once on his HF account (auto-approved).
