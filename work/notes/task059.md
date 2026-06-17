# task059 — fill the densest separator-cell(s) (cost 7287 -> 4885, +0.40) [claude-derive]

Rule (verified 266/266): fixed 11x11, color-5 separators at rows/cols 3 & 7 -> a 3x3 grid of 3x3
cells. ONE marker color C (nonzero, !=5) is scattered. Output keeps the separators and fills EVERY
cell whose marker-count == the GLOBAL MAX entirely with C; everything else (non-separator) -> 0. Ties
fill multiple cells (193/266 examples have a tie). Same-size 11x11.

## Construction (value space, FIXED grid — no extent detection needed)
- V value plane (1,11,11); `sep=(V==5)`; `C=ReduceMax(V*(1-sep))` = the single non-5 nonzero color
  (5 excluded, bg=0, so max = C whether C<5 or >5); `mc=(V==C)` marker mask.
- per-cell count: `cnt = Einsum('nrc,br,Bc->nbB', mc, BR, BC)` (1,3,3) where BR,BC are FIXED (3,11)
  band-membership initializers (rows [0,1,2]/[4,5,6]/[8,9,10]; separators 3,7 excluded).
- `maxc=ReduceMax(cnt)`; `fillcell=Equal(cnt,maxc)` (1,3,3).
- expand back: `fillexp = Einsum('nbB,br,Bc->nrc', fillcell, BR, BC)` -> 11x11 (0 on separators since
  BR/BC are 0 there).
- `Vout = 5*sep + C*fillexp`; Vp1=Vout+1, Cast uint8, Pad 11->30, Equal vs [1..10]. Grid is fixed
  11x11 so no IG/extent mask — out-of-grid handled by the 0-pad.

cost 4885 (params 430, memory 4455): ~8 (1,11,11) f16 planes (242B) + the 900B uint8 pad. The block
counts/fills are tiny (3x3). Modest win because it's same-size 11x11 (per-cell tax) but the LOGIC is
cheap, so it beats the fat automated net.

## Reusable: BLOCK-GRID COUNT+SELECT with FIXED separators. BR/BC (k,N) band-membership initializers
(separator lines = all-zero columns) turn any separator-gridded NxN into a kxk cell summary via
`Einsum('nrc,br,Bc->nbB')` (count/any/max per cell), select cells by a predicate on the kxk summary,
then `Einsum('nbB,br,Bc->nrc')` paints the selection back to full res. The BR/BC pair is the
[[task198]]-style block machinery but as plain fixed initializers (cheapest when separators are
constant). Pairs with ReduceMax+Equal for "fill the argmax cell(s)".

## Hidden-set assumptions
Fixed 11x11, separators always at rows/cols 3 & 7, one marker color, fill all global-max cells (held
266/266). Variable separator positions would need detection (CumSum band-index like [[task198]]).

## u8 value-chain golf — 4888 → 3919 (gate +0.2523, claude-derive, r155 queue). 266/266.
`scratch_task059_u8.py`. Fixed 11×11; keep color-5 separators, fill each block with its most-common
non-5 color (block-count Einsum). LOCKS f16/f32: Vf=Einsum f32 (value src); the block-count Einsum
chain mc/cnt/maxc/fc/fillexp stays f16 (no u8 Einsum). RECOVERED u8 (ints {0..10}): V=Cast(Vf→u8);
sep=Cast(sep_b→u8); nsep/vnon5/C(ReduceMax)/sep5/cf/Vout/Vp1/Vp1r. INSERT fillexp_u8=Cast(fillexp
f16→u8) for cf=Mul(fillexp_u8,C) (bridge past the Einsum-locked fillexp). The final Pad was ALREADY
u8 → DROP the now-identity Vu cast, Pad reads Vp1r. Consts five/one→u8 (palp1 already u8 [1..10],
pad 0 sentinel). Clean Einsum-cored value-tail.

<!-- team-merge-note -->
## team-merge adoption (2026-06-16): cost 3798→2236 (+0.530 pts)
Adopted byte-exact net from `submission-from-team/` (local train+test+arc-gen exact; opset 12).
- ops: Castx4, Greaterx2, MatMulx2, ReduceSumx2, Mulx2, Convx1, Slicex1, ReduceMaxx1, Subx1, Reshapex1
- working mem by dtype: u8:1022B, f32:404B, f16:344B, bool:140B
- dominant tensor: idx30 [1, 1, 30, 30] u8 (900B)
- optimization landed on: low-precision u8 planes; works on ~1x1 crop, Pad to 30 (output-free); reduced-channel intermediate C=1; Einsum/Conv value-plane collapse; reduction-based feature extraction
