# FIXES 13:35 (Sonnet 5.5)
1. gsync used rsync -a: t4 symlinks (data/base, decode_audio, public_audio, hints.json ...) were shipped as DANGLING links on gpu3. Now rsync -aL, and dangling data/ links on the VM are deleted before shipping.
2. Env step failed ("venv: File exists"): my earlier ln -s venv hack left a dangling symlink on the VM. Hack removed from the driver; the VM link is deleted; gpu_env_setup.sh builds a real venv (CPU onnxruntime).
3. Stale watchdog from dead driver 49720 stopped the VM mid-ship (13:45); all old watchdogs killed before relaunch.
4. Sweep launch skipped: the driver's pgrep -f guard matched its own ssh command line. Launched sweep_v2.sh directly on gpu3 (13:59); the driver's polling loop continues and sees SWEEP_DONE.
5. public_ids.jsonl carried absolute paths into the v1 dir (absent on gpu3): rewritten to sttft-v2 on t4 and gpu3; sweep_v2 retry loop resumed by itself.
6. First sweep pass lost the lr3e-5 run to the path bug (4 fast failures); sweep restarted clean for all 3 LRs at 14:06.
7. decode_ft.py --xlit takes ONE xlit-cache jsonl ({w,lang,out}); the driver passed dev_clin.json plus the cache (2 args). Now --xlit data/xlit_cache.jsonl. Added a 5-consult decode smoke (scripts/check_smoke.py: non-empty, own-script) before the full decode.
8. check_smoke.py KeyError on lang 'ta' (Tamil segments exist in decode_segs): script ranges extended, unknown langs not script-checked.
- 2026-12-05 17:06 term_metrics.py l.26: punctuation strip used [^\w], which in Python drops Indic vowel signs (Mn/Mc), so every native-script word lost its matras before romanisation (e.g. Telugu sinares -> sanarasa). Now keeps U+0900-U+0D7F. Backup term_metrics.py.bak-matra. Found by fable while answering V on drug-word accuracy. Adjacent: merge_windows.py l.43 has the same pattern; needs a check.
