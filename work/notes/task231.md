# task231 — horizontal period continuation, width 2x (cost 2006, was 33214, +2.81)

Rule: grid HxW (W 6..10); all rows share a global column period p in {1,2,3}
(in[:,c]==in[:,c-p] for c>=p; zero rows trivially periodic). Output = H x 2W,
out[:,c] = in[:, c-k*p] with k = max(0, ceil((c-W+1)/p)). Verified 267/267.

Construction (params 99, memory 1907):
- Detection: corr = Conv(input, input, pads=[0,0,0,8]) -> (1,1,1,9) horizontal
  lag match-counts; valid(p) iff corr[p] == H*(W-p); minimal-p via priority Mul
  + ArgMax + Gather (prio[0]=0 kills the always-valid lag 0).
- H, W from free row/col presence reduces.
- Apply: ONE Gather(input, idx (30,) int64, axis=3) -> "output" free. The whole
  one-hot column moves, so ch0 stays correct everywhere. Cells past 2W gather
  column 29 (always all-zero since W<=14) -> proper empty canvas.
- Index chain on (30,) f32 then a single Cast to int64.

Horizontal separable analog of task124; no GridSample needed (axis-3 Gather
covers per-column source selection when rows are untouched).

<!-- team-merge-note -->
## team-merge adoption (2026-06-16): cost 2002→1820 (+0.095 pts)
Adopted byte-exact net from `submission-from-team/` (local train+test+arc-gen exact; opset 12).
- ops: Gatherx6, Equalx3, Wherex2, Einsumx1, Castx1, Andx1, ReduceSumx1, Lessx1, Padx1
- working mem by dtype: u8:1340B, f32:84B, bool:35B
- dominant tensor: label_pad [1, 30, 30] u8 (900B)
- optimization landed on: low-precision u8 planes; works on ~5x5 crop, Pad to 30 (output-free); Einsum/Conv value-plane collapse; reduction-based feature extraction
