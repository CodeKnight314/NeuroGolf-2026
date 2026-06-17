# task160 — hit-detect + plus/box stamp (LLM-built; claude-derive trailing-zero trim)
## claude-derive WIN 4585 -> 3785 (+0.192). scratch_task136_concat3.py (TID 160)
Same trailing-zero-Concat idiom as t136: output uses colors 0,1,2 only;
Concat([out0,out1,out2, zero_b x7])->[1,10,10,10] trimmed to [1,3,10,10] + Pad
adds 7 channels. zero_b provably false. Byte-identical 265/265.

<!-- claude-derive 2026-06-16 -->
## fp16 demote (demote_v2.py): +0.1117 pts
Pinned-f32 island + boundary casts; byte-exact under scorer DISABLE_ALL.
