# task062 — edge-mirror stamping (SOLVED, 267/267)

cost 26096 (blend-wguesdon) -> 8122 (claude-derive,
scratch_task062_mirror.py), gain +1.17.

## Rule (derived from data, numpy-verified 267/267)
10x10 grids. One shape (color A != 2) + 2-marks hugging one side
(possibly a single 2). Output = bg 3 + (shape UNION its reflection
across the shared edge) painted A; the 2s coincide with the
reflection's first row/col.

## Architecture (8122 = 413 params + 7714 B, 10-frame)
- V1-domain einsum (E10). twob = Equal(Vh,3). A = (Vh > 1.5) & ~two
  — NOTE the V1-domain gotcha: Vh > 0.5 is true for EMPTY in-grid
  cells (V1=1); shape tests need > 1.5. Cost a full debug round.
- Orientation: ONE (4,1,3,3) neighbor-delta Conv on A16, x two16,
  ReduceMax [2,3] -> 4 side flags (which side of the 2s holds A).
  Works for single-2 marks (the failure mode of "2s share a column").
- t-line: t = 2*line -1/+1 via i64 scalar algebra on first-2-row/col
  (ArgMax of two16 row/col flags).
- Reflection: ONE clamped dynamic Gather per axis (idx = t - iota,
  Min/Max clamp) + validity vector (t-9 <= iota <= t), blended by the
  vertical-flag (Add of gated Muls).
- VO = Where(Max(A16, ref) > .5, Acolor1, 4); Pad 30; Equal pal1.
  The 1800B Pad is ~23% of total cost — 10x10 tasks are Pad-bound.

## Hidden-set assumptions
- Always 10x10; one shape, one 2-mark side; marks = reflection's
  first line (t formula); bg always 3.

## r145 (claude-derive) u8 AUDIT -> DRY (scanner false-positive, Conv/Max-locked)
scan_dtype +0.46 counted t30/t31 ([1,4,10,10] 800B each) as recoverable but t30=Conv(t27,i4) is
Conv-LOCKED f16 and t31=Mul(t30,..) inherits; t92=Max(t27,t91) is Max-LOCKED (no u8 kernel); the
net is Conv/Max/Min/ArgMax distance arithmetic. Only the final t94=Where/t95=Pad value tail (~900B)
is u8-able (~+0.12) -> not worth a standalone slot. FLOORED for u8 (the big mass is Conv/Max-locked).

## 2026-06-16 u8 output-frame demote (-> 7322, r218) [claude-derive]
Output frame Cast-before-Pad (generic_u8frame.py): value plane `t94` (integer, range-probed,
<256) -> Cast u8 -> Pad u8 (1800B->900B) -> Equal(u8 palette) -> output. Byte-exact,
function-preserving (hidden-SAFE even if WALL). Value path ['Conv', 'Einsum', 'Max', 'Min']-locked
(no u8 kernel) -> FLOORED for further dtype at 7322. The value-path lock does NOT block the
frame; a prior value-path DRY audit (if any) is orthogonal.

## 2026-06-17 FROM-SCRATCH REBUILD: 7322 -> 6746 (+0.082) [claude-derive]
`scratch_task062_reflect.py`. Replaced the Conv+MatMul distance-arithmetic with a
DYNAMIC ANTI-DIAGONAL MATMUL reflection (no Conv):
- Value plane Vh (Einsum f32, input-coupled) -> Cast f16; all planes f16 (MatMul/ReduceSum
  islands lock them at f16; u8 blocked there). Scalar centroid/Div island in f32 with
  cheap 0-d boundary casts (f16 Div has no local kernel).
- Mirror = reflect index x->s-x via M[i,j]=(i+j==s) built as Equal(CS, s) then MatMul.
  axiscol = |dc|>=|dr| selects col- vs row-mirror; s = 2p + sign(centroid_shape-centroid_2s).
  Centroids via weighted ReduceSum. Handles all 4 orientations + single-2 marks uniformly
  (numpy-verified 267/267 BEFORE building).
- Tail: Wval=3+U*(Acol-3) -> Cast u8 -> Pad u8 (sentinel 255) -> Equal(u8 palette) -> output.
  **u8 Pad kernel WORKS in local ORT** (1,1,10,10->1,1,30,30, 900B vs 1800B f16).
REMAINING FLOOR: ~15 f16 (10,10) planes @200B + Vh3 f32 400B (input-coupled) + Wpad u8 900B.
Further cut idea (untried): centroids via per-axis ReduceSum->(10,) vecs dotted with arange
(20B) instead of 4x (10,10) weighted-product planes (800B) -> ~+0.09 more.

## 2026-06-17 follow-up: 6746 -> 5918 (+0.131; total 7322->5918 = +0.213)
Realized the centroid cut: per-axis ReduceSum(mask,axes=[0])/[1] -> (10,) col/row vecs,
each Mul(arange) + ReduceSum -> numerator scalar. Replaced four (10,10) weighted-product
planes (800B) with eight (10,) vecs (~160B). Final net: ~26 nodes, Vh3 f32 (input-coupled)
+ ~12 f16 (10,10) planes + Wpad u8 900B. Floor now structural (MatMul/ReduceSum f16 islands).
