# task131 — r141 ONE-HOT OUTPUT COLLAPSE (r162, claude-derive)

Dtype-only/structural tail golf. The net ended:
  Equal(value[1,1,h,w], palette[1,10,1,1]) -> Y[1,10,h,w] bool -> Pad(Y) -> output.
Collapsed to: Pad(value -> [1,1,30,30], sentinel S∉palette) -> Equal(palette) -> output (FREE).
Eliminates the fat [1,10,h,w] one-hot Y, adds a 900B [1,1,30,30] padded value plane.
266/266 byte-exact; hidden-safe (only the pad band changes, -> empty, same as old bool-Pad 0;
box size unchanged so coverage == original). Tool: work/collapse_onehot.py. The rest of the net
(rule/morphology) is UNTOUCHED.

## 2026-06-16 u8 output-frame demote (-> 12922, r218) [claude-derive]
Output frame Cast-before-Pad (generic_u8frame.py): value plane `t155` (integer, range-probed,
<256) -> Cast u8 -> Pad u8 (1800B->900B) -> Equal(u8 palette) -> output. Byte-exact,
function-preserving (hidden-SAFE even if WALL). Value path ['Conv', 'CumSum', 'MatMul', 'Min', 'ReduceSum']-locked
(no u8 kernel) -> FLOORED for further dtype at 12922. The value-path lock does NOT block the
frame; a prior value-path DRY audit (if any) is orthogonal.
