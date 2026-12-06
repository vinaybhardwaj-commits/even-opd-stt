# indicconformer600m_consult_ft_v1 -- how the Mini router could load it (NOT deployed; the orchestrator decides)

What it is: ai4bharat/indic-conformer-600m-multilingual (MIT) with the encoder and the shared CTC head fine-tuned on Even consult audio.
Teacher text = Saaras v4 segment text (native script; Latin words transliterated with IndicXlit 1.1.3; digits spelled out in native script with the router's number words),
clinical spans corrected from verified term labels (accepted as is, no acoustic veto).
Tokenizer: vocab.json pieces unchanged. The original SentencePiece model is not available, so each training target is segmented the way the BASE model scores it best (CTC Viterbi over all valid piece paths, tok.py); agreement with the base model's own greedy segmentation is reported in data/align_report.json.

## IMPORTANT: what a CTC fine-tune does and does not change in the live router (correction of the first draft of this README)
The live router calls the :8082 indic_server with decoding="rnnt" on its PRIMARY Indic path (router_server.py l.1728 `indic_infer(seg_wav, L)` and l.1807 `indic_infer(seg_wav, L)`;
the default argument of indic_infer is "rnnt"). Only the LID fallback at l.1736 (`indic_infer(seg_wav, order[0], "ctc")`) uses CTC.
This fine-tune retrains the encoder and the shared CTC head. The RNNT heads (rnnt_decoder, joint_*) are NOT retrained and no longer match the fine-tuned encoder.
Therefore:
- Dropping the fine-tuned encoder into the router as-is would BREAK the RNNT path (stale joint network on a shifted encoder). Do not do that.
- A CTC-only deploy changes the router's behaviour only on the l.1736 fallback, unless the primary calls are also switched to decoding="ctc". That is a router change and a separate, later deploy decision.
- All numbers in the results come from OUR OWN CTC decode of the IndicConformer-routed segments (scripts/decode_ft.py), never from the router. The like-for-like control is the engine
  "mini-ctc-base" = the UNTOUCHED base weights through the same CTC decode (eval engine name mini_ctc_base). Fine-tune effect = ft_nohint minus mini_ctc_base. The router's current
  RNNT output ("mini") is reported too, but ft vs mini mixes the fine-tune effect with the RNNT-vs-CTC decoding difference; do not read it as the fine-tune effect.
- Getting the gain into the router's primary path needs one of: (a) switch the router's primary Indic calls to CTC (a router change, evaluate first), or (b) retrain/re-align the RNNT decoder
  and joint on the fine-tuned encoder (a new training job).

## Files
- indicconformer600m_consult_ft_v1.nemo : tar archive (model_config.yaml, model_weights.ckpt, vocab.json, language_masks.json, model_ctc.py, load_ft.py, spm/ if present). A NeMo-layout archive of the
  rebuilt model, not a stock EncDecHybridRNNTCTCBPEModel: the public multilingual model ships only as ONNX/TorchScript, so it was rebuilt as a NeMo ConformerEncoder + 5633-way CTC head
  (verified against the original ONNX: max |dlogp| 5e-5). BatchNorm layers are identity placeholders (the ONNX export folded the real BN into the depthwise conv): they are pinned to eval mode
  and frozen during training. Load with load_ft.py (needs nemo_toolkit==2.2.1).
- onnx_dropin/encoder.onnx(+data), onnx_dropin/ctc_decoder.onnx : same input/output names as the public repo files (audio_signal,length -> outputs,encoded_lengths; encoder_output -> logprobs). CTC only.

## Load path if the orchestrator decides to try it (Mini, ~/.cache/huggingface/hub/models--ai4bharat--indic-conformer-600m-multilingual/snapshots/<rev>/assets/)
1. Copy the snapshot dir to a NEW directory (e.g. ~/models/indicconformer-ft-v1/), never edit the live cache.
2. In the copy replace assets/encoder.onnx (+ its external data files) and assets/ctc_decoder.onnx with onnx_dropin/*. Keep preprocessor.ts, vocab.json, language_masks.json. (RNNT files stay but are stale: CTC only.)
3. Run it as a SECOND indic_server instance (new port) and call it with decoding="ctc" from a test harness. Do not repoint the live :8082 server, because its primary path is RNNT.
4. Word boosting (hint mode) is not in the router. It uses NeMo's CTC word spotter (nemo.collections.asr.parts.context_biasing, nemo_toolkit 2.2.1) over the CTC log-probs with a per-consult list
   (pre-consult history + Even clinical lexicon, transliterated to the segment script, never the same consult's prescription); see scripts/decode_ft.py (own word alignment + merge, because NeMo's
   helpers drop first characters when the vocab has a bare "_" piece).
5. Rollback = nothing to roll back while the live server is untouched.
Validate before any deploy: frozen eval v2 results (results_v2_ft.md: saaras, saaras_fill, mini, mini_ctc_base, ft_nohint, ft_hint), term_metrics.md, and base-vs-ft dev CER and FLEURS-dev CER (dev_base.json / dev_best.json).
