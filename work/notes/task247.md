# task 247 — derive log (2026-06-11)

## Rule (verified 269/269)
10x10, colored shapes. Colors with the MAX cell count win; output = winners
as columns ordered left-to-right, repeated max-count rows (M<=9, W<=3).
Winners share the same count, so centroid order == column-index-SUM order —
no Div ever needed. No position ties in data.

## What was there before (6168, 16.27 pts)
ReduceSum/ArgMax/Transpose/Where chain, 30 nodes.

## New net (2302, 17.26 pts, +0.99) — BROADCAST RANK, opset 14
Beats peer floor 3538. 64 params, 2238 B, 16 ops:
1. prof = ReduceSum(`input`, axes=[2]) -> (1,10,1,30) (1200 B, the only big
   tensor); counts = ReduceSum(prof); pos = MatMul(prof, iota30) — count and
   position both come off ONE profile read of the free input.
2. Slice ch1:10 (bg ch0 would dominate the max); M = ReduceMax;
   win = Equal(counts, M).
3. **Rank without ArgMax/Transpose**: Less((1,1,1,9), (1,9,1,1)) broadcasts
   to (1,9,1,9) pairwise pos_d < pos_c; And(winrow) masks losers; Cast +
   ReduceSum -> rank in 0..W-1. The channel-vs-width dim trick replaces all
   transpose machinery; Reshape (1,9,1,1)->(1,1,1,9) is the only reorient.
4. Emit in BOOL (1 B/elt): colwin = And(Equal(rank, iota3), win); rowless =
   Less(iota9, M); final = And -> (1,9,9,3) 243 B. ONE Pad adds ch0 at the
   channel FRONT ([0,1,0,0,...]) + canvas. No ch0 logic at all (outputs have
   no 0 cells).

## Generalizable tricks (added to findings)
- Sort/rank K items = broadcast pairwise Less in (channel x width) dims +
  masked count. Works for any "order the winners" task.
- When tied entities share a normalizer (equal counts), centroid comparisons
  reduce to raw weighted sums — Div-free.
- Pad can add the ch0 plane (pads[1]=1) — emit (1,9,...) bool and never
  compute background.

Build: scratch_task247_rank.py (repo root).
