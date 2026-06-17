# task17 — periodic-pattern matcher (cost 33807 -> 30218, +0.112 r171 claude-derive). 266/266.
blend-galaxy2025 net; detects best period (p5/p6/p7 block tilings) and reconstructs. value_info
has NO static shapes (profiler-observed cost).

## r171 FULL-FRAME ArgMax->Einsum label swap (claude-derive). HEAD ONLY; labels_u8 byte-identical.
`scratch_task017_einsum.py`. Head: ArgMax(input, axis1, keepdims=1) -> labels_i64 [1,1,30,30]
i64 (7200B) -> Cast u8. For one-hot input the ArgMax color == Einsum(input,[0..9]). Swapped to
`Einsum('nchw,c,a->nahw', input, arange(0..9), ones[1])` -> [1,1,30,30] f32 (3600B) DIRECTLY
(the size-1 'a' axis avoids a reshape that would DOUBLE the f32 to 7200), then the existing
Cast(->u8) reads it. -3600B (i64 7200 -> f32 3600). NOTE arange is [0..9] here (raw color),
NOT [1..10] (no color+1 sentinel — the downstream expects raw labels 0-9, bg/o.o.g both ->0).

## r187 RE-ONEHOT-TAIL-COLLAPSE (lever I) 30218 -> 26708, +0.1235 claude-derive. 266/266.
`scratch_task017_reonehot.py` — surgical rewrite of the verified net, byte-IDENTICAL.
Old tail (the fat re-onehot): Equal(selected_p9 u8[1,1,21,21], palette[0..9]) -> output21_bool
bool [1,10,21,21] = 4410B, then Pad(output21_bool, [..9,9], cval=False) -> output. The 10-ch
bool one-hot at 21x21 is the cost.
New tail: Pad(selected_p9, [..9,9], cval=u8 100) -> value30 u8 [1,1,30,30] (900B); then
Equal(value30, palette[0..9]) -> output (writes "output" DIRECTLY = FREE). -4410 +900 = -3510B.
WHY byte-identical: in-grid [0:21,0:21] is the same Equal(value,palette); padded [21:30] region
is all-zero in BOTH (original: Pad bool with False; mine: value 100 -> Equal vs {0..9} all-False).
So whatever the original emits, mine emits identically -> guaranteed 266/266 (and hidden-safe).
SENTINEL 100 must be outside palette {0..9}; pad value plane (1 ch) NOT the 10-ch one-hot.
GENERAL: any net ending Equal(value21,palette)->onehot21->Pad-to-30 collapses this way; pad the
1-channel value plane with an off-palette sentinel and Equal straight into the free output.

## r201 STRUCTURAL: sentinel-fold the shared nonzero mask into the Equals (26708 -> 24944, +0.0683, claude-derive)
`scratch_task017_sentfold.py` — surgical edit, 266/266 byte-identical. DISPROVES the "17 floored"
tag (that was the dtype + re-onehot-tail levers; this is an orthogonal lever-O plane-count fold).
The 5 periods each did pN_ok = And(pN_eq, input_nonzero21_bool); nonzero = Greater(input_label21,0)
= (label!=0), SHARED across all 5. pN_label21 in {0..9}. Fold the mask into the COMMON operand once:
bg=Equal(input_label21,0); input_label21_sent=Where(bg,100,input_label21) [0->off-palette 100];
then pN_eq'=Equal(pN_label21, sent) IS pN_ok (bg cell: Equal(<=9,100)=False==And-False; nonzero:
unchanged). Drops 5 And planes (pN_ok, 5x441) + nonzero (441), adds bg+sent (2x441) = -1764B.
Reused consts pad_sentinel100 + zero_u8. Byte-identical -> hidden-safe.
## FLOOR (confirmed dtype-locked, do NOT re-attempt dtype): ng_lab4d f32 [30,30] 3600B is the
Einsum label plane reading f32 `input` (input-reader wall). The 5 pN_ok_f f16 [21,21] 4410B are
f16 ONLY for the ReduceSum count (no u8 ReduceSum kernel; AND the count can exceed 255 -> u8 would
overflow even if a kernel existed). Everything else already u8/bool 1-byte. Remaining wins need
fewer than ~5 period hypotheses (algorithm change, hidden-risky) — this fold took the clean
structural slack. Floor estimate 2961 is a peer artifact (simple periodic tasks); this 5-hypothesis
periodic-matcher genuinely needs ~25K of working planes.

## r215 DRY — CONSTRUCTION FLOOR PROOF (claude-derive, 24944, no change)
Analyzed for a 4th win; **net is at its construction floor**. Documented so no agent re-derives.
The net = f32 reader → 5 period-scoring chains (P∈{5,6,7,8,9}) → score → select-by-max → Pad → re-onehot.

THREE big buckets, all PROVEN irreducible:
1. **Reader `ng_lab4d` 3600B f32 (+ labels_u8 900 = 4500).** Per-cell color label from the one-hot
   input REQUIRES touching input (f32 [1,10,30,30]); the cheapest f32 op output capturing the label
   is [1,1,30,30] f32 = 3600 (channel already collapsed by the Einsum). →u8 900. r171 already swapped
   the old i64 ArgMax (7200) for this. f32-INPUT-READER trap: can't downcast (a pre-cast of input→f16
   is 18000B). WALLED.
2. **Scoring `pN_ok_f` 4410B (5×882 f16).** = Cast(pN_eq bool→f16)→ReduceSum. The f16 (882) is forced
   because the match-count over the 21×21 region reaches 441 > 255 → OVERFLOWS u8; no 1-byte type holds
   441, and opset-13 ReduceSum output dtype == input dtype (no widening cast). The DUAL route (u8
   perfect-test: ReduceMin of OK_mask=Or(eq,bg), max=1 fits u8) costs eq[441]+OK_bool[441]+OK_u8[441]
   = 1323/period — IDENTICAL to current eq[441]+ok_f[882]=1323. The f16's extra byte == the bg-OR's
   extra bool, EXACTLY. And mismatch_count = N_nonbg − score (N_nonbg const across periods) ⇒ max-score
   and min-mismatch pick the SAME period set ⇒ byte-identical output either way. LOCKED, two ways.
   (u8 scoring would only work if grids were provably ≤15×15 (≤225<256) — hidden-UNSAFE; crop=21 ⇒ up
   to 441.)
3. **Selection cascade `selected_p5..p9` 2205B (5×441 u8).** Picking one of 5 reconstructions needs
   either a Where cascade (5 named outputs, 441 each) or a stack+gather (Concat 2205 + …) — cascade is
   the cheaper of the two and each Where output is a required named tensor. Max-cascade or weight-sum
   variants have the same 5×441 footprint. IRREDUCIBLE.
The remaining u8 blocks/slices (p5/p6 reshape 900, p7/p8/p9 slice+blocks ~2785) are forced by the
STATIC-SHAPE period enumeration: a runtime period P can't drive a static [.,P,.,P] Reshape+ReduceMax,
so all 5 periods MUST be enumerated explicitly (P∈{5,6,7,8,9} covers all true periods 2–9 via
divisibility: 2|6,8 · 3|6,9 · 4|8). No CSE slack (every eq/ok_f/selected has exactly one consumer).
**Slack 2.13 is vs the clear_colors FAMILY floor (2961) — a 1-D-sequence problem; task17 is 2-D
tile-period detection, structurally a 5-period scorer, and 24944 IS its floor. Don't re-pass for dtype/
CSE/tail levers — all swept. Only a fundamentally different algorithm (none cheaper known; task110's
per-cell-vote variant costs MORE at 34663) could beat it.**
