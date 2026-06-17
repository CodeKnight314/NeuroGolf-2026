# task086 — Slice→1×1-Conv fusion (convfuse.py, tick 20)
Old: `Slice(input)->(1,C,h,w) f32 -> Conv(K×C×1×1 weight)` — the f32 slice plane was the cost.
The 1×1 Conv is the V1-domain value-plane collapse (12x12, biggest). Fused Slice+Conv into one
`Einsum('ncHW,kc,hH,wW->nkhw', input, wkc, eyeH, eyeW)`, eliminating the slice plane, no type
change downstream. 16409 → 11596. See findings.md "Slice→1×1-Conv FUSION".
