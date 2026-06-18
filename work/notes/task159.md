# task159 — r141 ONE-HOT OUTPUT COLLAPSE (r162, claude-derive)

Dtype-only/structural tail golf. The net ended:
  Equal(value[1,1,h,w], palette[1,10,1,1]) -> Y[1,10,h,w] bool -> Pad(Y) -> output.
Collapsed to: Pad(value -> [1,1,30,30], sentinel S∉palette) -> Equal(palette) -> output (FREE).
Eliminates the fat [1,10,h,w] one-hot Y, adds a 900B [1,1,30,30] padded value plane.
266/266 byte-exact; hidden-safe (only the pad band changes, -> empty, same as old bool-Pad 0;
box size unchanged so coverage == original). Tool: work/collapse_onehot.py. The rest of the net
(rule/morphology) is UNTOUCHED.

## 2026-06-16 u8 output-frame demote (-> 8965, r218) [claude-derive]
Output frame Cast-before-Pad (generic_u8frame.py): value plane `t90` (integer, range-probed,
<256) -> Cast u8 -> Pad u8 (1800B->900B) -> Equal(u8 palette) -> output. Byte-exact,
function-preserving (hidden-SAFE even if WALL). Value path ['Div', 'Floor', 'Max', 'Min', 'ReduceSum']-locked
(no u8 kernel) -> FLOORED for further dtype at 8965. The value-path lock does NOT block the
frame; a prior value-path DRY audit (if any) is orthogonal.

## tick82 — FLOOR ANALYSIS (dry). 71-node bbox-crop, cost 8965. Two 1200B f32 readers (t39,t40 =
ReduceMax(input) per-color row/col profiles) dominate, reader-floored. The 14x14 f16 392B crop-logic
planes (t80-t90) are float-locked by t82=Max(t80,t81) (u8 Max unimpl). Tail already u8 value-plane +
Pad(sent 100) + Equal. No clean demote.

## r-tick u8-TAIL WIN — 8965 → 7065 (+0.2382) [claude-derive]  ← OVERTURNS tick82 "no clean demote"
`scratch_task159_u8tail.py`. tick82 declared the t80-t90 region locked by t82=Max. The tick92 lever
(`Max(a,b) ≡ Where(Greater(a,b),a,b)`, all u8-safe) UNLOCKS it. The tail holds only 0/1 masks, colors
0..9, +100 offsets (max 209 < 256) → u8-safe. Retargeted bool/value Casts {t36,t50,t73,t75,t77,t84,
t87}→u8; Gather/Mul/Add inherit u8; t82=Max→Where(Greater); dropped t90u8 identity Cast (Pad reads t90).
Fractional scale planes (t29/t65=(count+4)/4) + Div/Floor/Min index math stay f16. 265/265 exact.
LESSON: a prior "Max-locked, no demote" verdict is now stale — re-audit Max/Min-locked f16 regions with
tick92 where-max/where-min.

## ⚠️ value_info MUST be preserved (do NOT `del g.value_info[:]`)
t159 has a DATA-DEPENDENT Slice (t49=Slice(input, t47, t48) with computed starts/ends). The scorer
sizes such planes from static value_info; with value_info deleted, strict inference can't size the
dynamic Slice and the profiler crashes on the all-zero dummy input → `cost None / ready False`.
FIX: keep g.value_info, patch only the demoted planes' elem_type to UINT8 in place (shapes unchanged),
drop the removed plane's entry, add the new t82g entry. General rule for any dynamic-Slice net.
