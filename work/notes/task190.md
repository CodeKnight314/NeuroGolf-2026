# task190 — diagonal ray extension from a 2x2 block (cost 11204 -> 5928, +0.64) [claude-derive]

Rule (verified 266/266): fixed 10x10, single color C. A solid 2x2 block at top-left (p,q) with up
to 4 diagonal "spark" cells one step off its corners. Each present spark extends a diagonal ray
outward to the grid edge. The rays lie on the block's two diagonals:
- MAIN diagonal c-r = q-p: TL spark (p-1,q-1) -> ray up-left; BR spark (p+2,q+2) -> ray down-right.
- ANTI diagonal c+r = p+q+1: TR spark (p-1,q+2) -> ray up-right; BL spark (p+2,q-1) -> ray down-left.
Block kept; rays + block all color C.

## Construction (N=10)
- V-plane crop; C = ReduceMax(V) (one color). nz = Greater(V,0.5).
- Block top-left (p,q): Conv(nz, ones 2x2, pad bottom-right) == 4 (only the solid 2x2 hits 4;
  isolated sparks <=2). Then ArgMax of the ==4 mask's row/col occupancy.
- Spark presence: row-extract the two corner rows (p-1, p+2) via ReduceMax(V*Eq(row,.)), then col-pick
  at q-1 and q+2; Greater(.,0.5) -> 4 booleans TLs/TRs/BLs/BRs.
- Rays via the diff (c-r) and sum (c+r) constant matrices: mainM = Equal(diff, q-p), antiM =
  Equal(sum, p+q+1). Gate by row band: rUp=(row<p), rDn=(row>p+1). mainRay = mainM & ((rUp&TLs) |
  (rDn&BRs)); antiRay = antiM & ((rUp&TRs) | (rDn&BLs)). Spark bools (1,1,1,1) broadcast into the And.
- block band mask; out = block | rays; outV = C*out; value+1; Pad; Equal(palp1).

cost 5928 (params 556, memory 5372) — fatter than the other small-grid wins (~30 nodes, two diff/sum
matrices + 2 row-extract planes), but still +0.64. A diagonal-ray task is a natural diff/sum-matrix
fit.

## Hidden-set assumptions
Fixed 10x10; single color; exactly one solid 2x2 block; sparks (if any) are single cells exactly one
diagonal step off a corner; rays run to the edge. arc-gen covers 0-4 sparks and block position.

## Reusable: diff (c-r) AND sum (c+r) matrices together pin BOTH diagonals through a point; gate a
half-ray with a row/col-band bool (rUp/rDn) ANDed with a presence flag. (See findings.md
"DIFF-MATRIX OFFSET ... + GATED DIAGONAL DRAW"; the sum-matrix is its anti-diagonal twin.)

## r145 (claude-derive) u8 3-zone golf 5928 -> 4324 (+0.316), 266/266 exact, gated+adopted
Single-colour-shape ray/block stamp. 3 zones bridged by bool: (A) occupancy nz->nzf->cnt2=Conv(
nzf,k2)->blk->blkf->prow/pcol->ArgMax(pi/qi) KEEP f16 (Conv + ArgMax NO u8 kernel; four16 matches
cnt2). (B) SIGNED coords pf/qf + md=Sub(qf,pf)/pm1=Sub(pf,1)/qm1 go NEGATIVE -> f16 (consts iotaR/
iotaC/diff/summ/one16/two16 stay f16, compared to signed coords). (C) value plane -> u8: Vh=Cast(V
f32->u8 DIRECT (einsum exact int), C=ReduceMax (shape colour), corner gather-by-mask vrm1_/vTL/...
(Mul(value,onehot-row/col-mask)->ReduceMax = single-cell, u8 ReduceMax OK), outMf/outV/Vp1/padded
(1800B prize). THRESHOLD half16=0.5->u8 0 (value-side Greater only). SPLIT one16->one16u8 for Vp1.
Builder: scratch_task190_u8.py. Same 3-zone template as task225/342 (ArgMax-occupancy + value-u8).
