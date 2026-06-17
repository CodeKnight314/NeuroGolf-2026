# task 259 — derive log (2026-06-11)

## Rule (verified 266/266 in numpy BEFORE building)
Background color 1. Output = tight bounding box of the non-1 cells, with in-box
1s recolored to 0. Grids <= 7x7, bbox <= 3x3, colors 1-9, no 0 in inputs.
GOTCHA: a bbox can contain all-background rows/columns (e.g. "3 0 2" with the
middle column empty) — extents are last-first+1, NOT lit-line counts.

## What was there before (6425, 16.23 pts)
Two Convs + ArgMax x4 for bbox edges; Gather/Sub/Clip/Less chain (41 nodes).

## New net (2124, 17.34 pts, +1.11) — CONV-CROP + EDGE-KERNEL SHIFT, opset 14
Beats the peer floor (2805). 264 params, 1860 B, 24 nodes:
1. **Conv-crop off free `input`**: kernel (1,10,24,1), palette weights on
   kernel row 0 only (bg ch1 weighs 0, c->c) — kernel HEIGHT 24 crops rows
   30->7 with no Slice of the one-hot (a (1,8,7,7) crop alone would be 1568 B;
   this path is 840 B + col Slice to 7x7 = 196 B, at 240 params).
2. Profiles: ReduceMax(vraw)/Min -> binary; CumSum fwd/rev; first-lit one-hot
   L = Equal(cf,1)*b; fill = Min(cf,1)*Min(cr,1) (first..last inclusive).
3. **Edge one-hot used DIRECTLY as the shift kernel**: when the target
   position is 0, no 131-style correlation is needed — vr = Conv(vraw, W=Lr,
   pads=[0,0,2,0]) then vc = Conv(vr, W=Lc, pads=[0,0,0,2]) lands the bbox at
   the top-left 3x3 (separable, output already cropped to 3x3 by end-pads).
4. **Mask = the fills shifted by the SAME kernels** (two more tiny Convs,
   (1,1,3,1)/(1,1,1,3)); ibs = outer Mul. Out-of-bbox cells are already 0
   (everything non-bbox is bg -> value 0), so vals = vc + ibs: in-box bg -> 1,
   color c -> c+1, outside -> 0.
5. Equal(vals, [1,99,3,4,...,10]) -> (1,10,3,3) bool; Pad -> `output` (free).

## Generalizable tricks (added to findings)
- Conv kernel height/width = cheap row/col CROP of the free input (out_H =
  30-kH+1); fold the palette into kernel row 0. Beats Slice-of-one-hot
  whenever the window is small.
- "Move bbox to top-left" = two separable Convs with the first-lit one-hots
  as dynamic kernels + end-pads; shift the fill vectors with the same kernels
  to get the in-output mask. No ArgMax/Gather/iota anywhere.

Build: scratch_task259_bbox.py (repo root).

## 2026-06-11 later: peer floor dropped to 262 (!)
262 total leaves no room for even one 30-vector profile (120 B) given the
90 B eq tail — implies a primitive we don't have (or floor-data pollution).
My 2124 stands; revisit only with a genuinely new idea, not variations of
the conv-crop/edge-kernel approach.
