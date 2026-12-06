# Even OPD STT v0.2 -- indicconformer600m_consult_ft_v02 (NOT deployed; the orchestrator decides)

What it is: ai4bharat/indic-conformer-600m-multilingual (MIT), encoder + shared CTC head fine-tuned on Even consult audio (about 4x the v0.1 audio), and the RNNT heads
(prediction net, joint, 22 per-language post-nets) retrained on the fine-tuned encoder, so the Mini router's PRIMARY path (decoding="rnnt") can run it. v0.1 retrained the CTC branch only and could not.

## How it was built
- Stage A (CTC): encoder + CTC head fine-tuned from the BASE model (not from v0.1). LR sweep 1e-4 and 3e-4, 3 epochs, 10% warmup + cosine, eval every 10% of the steps. Winner = lowest dev CER (fixed CER, Indic vowel signs and viramas count)
  with FLEURS-dev CER at most 10% worse than base. BatchNorm stays frozen (identity placeholders from the ONNX export) and in eval mode; train-vs-eval logit equality is asserted before training.
- Stage B (RNNT): the stage-A encoder is FROZEN; only the RNNT heads train, with the RNNT loss, starting from the public ONNX weights. Dev CER with RNNT greedy is reported next to CTC (out/rnnt/evals.jsonl).
- Teacher text: Saaras v4 segments (native script, Latin words transliterated with IndicXlit, digits spelled in native words), Neon window rewrites with the v0.1 merge rules, clinical spans from verified labels.
- Data: v0.1 consults + 984 incomplete-label consults + proven-clean unlabelled consults; held-out (594 patients) and test-split patients are excluded by patient key; the build asserts it.

## RNNT conventions (settled with evidence, logs/rnnt_idcheck.json, logs/rnnt_equiv.json)
- The prediction-net embedding (5633 x 640) is indexed by LOCAL per-language piece ids 0..255; the start symbol is 5632; blank = 256 in every language's 257-way output. Max 10 symbols per frame in greedy decoding, as in the HF code.
- ONNX LSTM gate order (i,o,f,c) differs from torch (i,f,g,o); model_rnnt.py permutes it. The rebuilt torch heads match the public ONNX to 6e-6 (decoder), 2e-6 (joint_enc), 2e-4 (post nets), and give identical greedy text.

## Files
- indicconformer600m_consult_ft_v02.nemo : tar archive: model_config.yaml, model_weights.ckpt (encoder + CTC head), rnnt_heads.ckpt, vocab.json, language_masks.json, preprocessor.ts, model_ctc.py, model_rnnt.py, load_ft.py. Load with load_ft.py (nemo_toolkit==2.2.1).
- onnx_dropin/ : encoder.onnx(+external data), ctc_decoder.onnx, rnnt_decoder.onnx, joint_enc.onnx, joint_pred.onnx, joint_pre_net.onnx (unchanged ReLU), joint_post_net_<lang>.onnx x22.
  Same file names and the same input/output names and layouts as the public repo, so the router's model_onnx.py loads them as is.
- equivalence.json : every exported file vs torch in eval mode (m.eval() was called after each torch.onnx.export) on random inputs, and greedy CTC and RNNT text torch-vs-ONNX on real dev audio.
- SHA256SUMS : checksums of every file here.

## Load path if the orchestrator decides to try it (Mini)
1. Copy the HF snapshot dir to a NEW directory; never edit the live cache.
2. In the copy replace assets/encoder.onnx (+ data files), ctc_decoder.onnx, rnnt_decoder.onnx, joint_enc.onnx, joint_pred.onnx, joint_pre_net.onnx and the 22 joint_post_net_*.onnx with onnx_dropin/*. Keep preprocessor.ts, vocab.json, language_masks.json.
3. Run it as a SECOND indic_server instance on a new port and compare with decoding="rnnt" and "ctc" in a test harness before any repoint of :8082. Rollback = nothing to roll back while the live server is untouched.
Validate before any deploy: out/results_v02.md (paired tables on the frozen 572-consult eval), out/term_metrics_v02.md (clinical term recall with patient-bootstrap CIs), dev and FLEURS-dev CER (out/sweep_result.json, out/rnnt/evals.jsonl).
