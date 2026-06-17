# task114 — replicate-pad + corner-zero, variable 2-3 grids -> (H+2)x(W+2)

RULE (266/266): output = replicate-pad the input by 1 on every side (edge mode), THEN zero
the 4 corner cells. Grids (H,W) in {2,3}x{2,3}; output (H+2)x(W+2). Out-of-grid output cells
(the unused 5th row/col when H or W = 2) are EMPTY (no color, not even 0).

## r170 WIN — Einsum value plane + Gather index (1249 -> 868, +0.364, claude-derive). 266/266.
`scratch_task114_einsum.py`. Surgical rewrite of the banked net; the proven downstream
(extent detect, gather DATA = [9 cells, 255, 0], GatherElements, re-onehot Equal(palette),
Pad->output) is BYTE-IDENTICAL. Two front pieces swapped cheaper:
- VALUE PLANE: Slice crop [1,10,3,3] f32 (360B) + ArgMax i64 (72B) ->
  Einsum('nchw,c,Hh,Ww->nHW', input, arange(10), eye3x30, eye3x30) -> [1,3,3] f32 (36B)
  -> Cast u8 -> Reshape [1,1,3,3]. For a one-hot input sum_c c*onehot == ArgMax color
  (all-zero/color0 -> 0); verified 0/266 mismatch. ONE shared eye[3,30] (selects rows/cols
  0,1,2) serves BOTH axes = 90 params not 180. Cast-before-reshape (u8 reshape cheaper).
- INDEX SELECT: the 2-level Where mux (3x i32 [1,1,25] = 300B) picking among 4 precomputed
  index arrays C13..C16 -> ONE Gather of a [4,25] table. sel = 3 - 2*h3 - w3 (u8) maps
  (H3,W3)->0=C13, (H3,W2)->1=C14, (H2,W3)->2=C15, (H2,W2)->3=C16. h3/w3 = the existing u8
  extent results Reshape_1/2_reshaped (old bool Cast_2/Cast_4 dropped). Gather index must be
  int32 -> one Cast(sel->i32).

cost 868 = params 259 (eye 90 + table 100 + arange 10 + small) + mem 609. The eye-matrix 90
params is the price of killing the 360B f32 crop (net still -296 on the front-end).

## index-table reshape fold (868 -> 765, +0.126, claude-derive). 266/266.
`scratch_task114_idxfold.py`. Surgical fold of the banked net, function byte-identical.
GatherElements needs an int32 [1,1,25] index. The old net built it as Gather(table[4,25],
sel)->ng_gidx[1,25] i32 (100B) -> Reshape([1,1,25])->Where_2_output (100B) -> GatherElements.
The Reshape's 100B intermediate is pure waste: store the table as **[4,1,25]** (same 100
values) so Gather emits [1,1,25] DIRECTLY into GatherElements. Drops the Reshape node, the
ng_shape1125 const (3 params), and the ng_gidx[1,25] dup (100B). cost 765 = params 256 + mem 509.
LESSON (reusable): a Gather feeding an op that wants rank-R indices should store its TABLE
pre-shaped to [K, *target] so the Gather output already has the target rank — never Gather
then Reshape (the reshape's output is a counted dup of the index plane).

## Hidden-set assumptions (inherited from the banked net, UNCHANGED)
- Extent detect = "3rd row/col has any nonzero in the value plane" -> assumes a full-size
  grid's bottom row / right col is not entirely color-0. Banked net relied on this; the
  rewrite preserves the exact Slice/Equal/Not/ReduceMax detection, so same correctness.
- Value plane via Einsum is identical to ArgMax for valid one-hot input (proven on data).
