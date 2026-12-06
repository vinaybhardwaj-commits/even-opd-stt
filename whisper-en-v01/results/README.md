# whisper-large-v3-turbo-consult-en-v01

Full fine-tune of openai/whisper-large-v3-turbo on Even consult English speech (OPD consult recordings). Not deployed; ggml f16 is a drop-in for whisper.cpp (same layout as ggml-large-v3-turbo.bin).

## Data

- train: 26523 windows, 136.62 h, 1470 consults, 1116 patients (windows with a corrected clinical label: 309)
- dev: 1631 windows, 7.93 h, 82 consults, 60 patients (windows with a corrected clinical label: 19)
- Teacher text: Saaras v4 English-tagged segments, grouped into windows of at most 29.5 s. Clinical words corrected from Gemini-4 audio-confirmed labels (signed-prescription terms): replace only a near-phonetic misspelling of the term; keep the heard form when the speaker said a generic or description; drop a window whose spoken term is absent from the text.
- Filter: windows whose Saaras text disagrees with the base model decode (WER above 0.6, 0.35 for mixed-language consults, 0.9 with a clinical label) are dropped. Training format: 50% with segment timestamps, 50% without.
- Excluded: all 600 frozen held-out consults and every consult of a held-out patient (asserted in build_data.py and in train.py); pool consults with pool_set=unknown; consults with no patient mapping.
- Build counters: {"excl_patient_unknown": 215, "excl_heldout_patient": 108, "excl_heldout_uid": 579, "lab_already_correct": 183, "drop_tainted": 6210, "drop_lt3words": 2410, "drop_short": 5449, "drop_unresolved_label": 379, "lab_heard_in_text_kept": 112, "lab_unresolved": 252, "drop_rate": 29, "lab_replaced_heard_with_canonical": 17, "lab_replaced_term_span": 65}

## Training

bf16 autocast, fp32 master weights, AdamW lr 1e-5, 10% warmup then linear decay, 3 epochs, effective batch 32. Evaluated every 10% of steps: dev WER (patient-disjoint), clinical-term dev recall, LibriSpeech test-clean (400 utts) WER with a guard of 1.10x base.

| step | dev WER | clinical recall (n) | LibriSpeech WER | guard |
|---|---|---|---|---|
| 0 | 0.24258 | 0.8696 (23) | 0.01887 | - |
| 248 | 0.23168 | 0.8696 (23) | 0.0216 | - |
| 497 | 0.2115 | 0.8696 (23) | 0.02197 | - |
| 745 | 0.2167 | 0.8696 (23) | 0.0216 | - |
| 994 | 0.19647 | 0.8696 (23) | 0.02222 | - |
| 1242 | 0.18405 | 0.8696 (23) | 0.0211 | - |
| 1490 | 0.18544 | 0.8696 (23) | 0.0206 | - |
| 1739 | 0.18276 | 0.8696 (23) | 0.02048 | - |
| 1987 | 0.18137 | 0.8696 (23) | 0.02085 | - |
| 2236 | 0.17876 | 0.8696 (23) | 0.01998 | - |
| 2484 | 0.17786 | 0.8696 (23) | 0.02023 | - |

Best checkpoint: {"step": 2484, "tag": "s2484", "dev_wer": 0.17786, "clin_recall": 0.8696, "clin_n": 23, "ls_wer": 0.02023, "eval_sec": 165.7, "guard_ok": true}

## Held-out English windows (reference = Saaras v4 English text)

### all_english_windows (6043 windows, 26.9 h; reference = Saaras v4 English text)

| engine | WER | WER minus base (95% CI, consult bootstrap) | clinical recall | positives |
|---|---|---|---|---|
| base | 0.3001 | - | 0.496 | 284 |
| ft_best | 0.2076 | [-0.1018, -0.0839] | 0.539 | 284 |
| ft_final | 0.2076 | [-0.1018, -0.0839] | 0.539 | 284 |

### consults_with_mini (2640 windows, 11.8 h; reference = Saaras v4 English text)

| engine | WER | WER minus base (95% CI, consult bootstrap) | clinical recall | positives |
|---|---|---|---|---|
| base | 0.2805 | - | 0.508 | 118 |
| ft_best | 0.1936 | [-0.0999, -0.0749] | 0.542 | 118 |
| ft_final | 0.1936 | [-0.0999, -0.0749] | 0.542 | 118 |
| mini | 0.5658 | [0.2568, 0.3179] | 0.339 | 118 |
| mini_whisper | 0.5614 | [0.253, 0.3123] | 0.305 | 118 |

Mini rows are the router transcripts (words assigned to windows by linear time interpolation inside coarse segments), so they carry an alignment penalty that base and fine-tuned window decodes do not.

## ggml conversion check (whisper.cpp greedy vs HF greedy on 3 held-out windows)

```
{
 "f16": {
  "wer_vs_hf_greedy": [
   0.0,
   0.0,
   0.0
  ],
  "mean": 0.0,
  "sample": "Okay, examination. Yes and so. Normal nose, D. N. S. There won't be any external changes whatever we do inside because your nose is perfect, looks completely normal. Yeah, yeah."
 },
 "q5_0": {
  "wer_vs_hf_greedy": [
   0.0,
   0.068,
   0.0
  ],
  "mean": 0.0226,
  "sample": "Okay, examination. Yes and so. Normal nose, D N S. There won't be any external changes whatever we do inside because your nose is perfect, looks completely normal. Yeah, yeah."
 }
}
```

## Spend (INR, estimates)

```
{"neon_labels_en1": 421, "gpu_rental_start": 0, "gpu_rental_total": 1631}
```

## Files

- ggml-whisper-large-v3-turbo-consult-en-v01-f16.bin: whisper.cpp model. Mini install = copy over the large-v3-turbo model path (not done).
- hf/: transformers fp16 weights, tokenizer, feature extractor (best checkpoint).
- SHA256SUMS, evals.jsonl, heldout_results.*, build_report.json, final_report.json, train.log.
