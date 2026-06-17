# task362 — relocate cross away from noise (cost 11939 -> 4461, +0.98) [claude-derive]

Rule (verified 267/267): fixed 10x10, exactly colors {0, 5, C}. A full cross (one complete row R +
one complete column C0 of color C) plus a small cluster of n color-5 "noise" cells in one quadrant.
Output = the cross translated AWAY from the noise by n in EACH axis (n = noise-cell count), noise
removed, all else background. (Locally the noise is always top-right so the move is always
down-left, but the build computes the signed direction so it is hidden-set-safe for any quadrant.)

## Construction (N=10) — single color plane, no shift matrix needed (a cross is just two lines)
- V-plane crop; C = sum_k k*present[k] with idx 0,5 zeroed (present = ReduceMax over spatial).
  Cmask=Equal(V,C), Five=Equal(V,5).
- cross indices: R = ArgMax(ReduceSum(Cmask over cols)), C0 = ArgMax(ReduceSum(Cmask over rows))
  (the full row/col dominates the per-axis C-count).
- displacement, division-free: n = sum(Five). Sr = R*n - sum(Five*iotaR) = sum_noise (R - r);
  sign(Sr) = sign(R - mean_noise_row). dr = n*Where(Sr>0, +1, -1); dc likewise from Sc. newR=R+dr,
  newC=C0+dc.
- render: crossmask = Or(Equal(iotaR, newR), Equal(iotaC, newC)) -> the two relocated full lines.
  outV = C*crossmask; value+1; Pad to 30; Equal(palp1) -> output.

cost 4461 (params 367, memory 4094). +0.98.

## Hidden-set assumptions
Fixed 10x10; exactly {0,5,C}; one full cross; noise a single cluster in one quadrant (so the signed
sum gives a clean direction); new cross stays in-grid (held 267/267, 0 off-grid). The signed-sum
direction generalizes beyond the locally-constant top-right noise.

## Reusable: SIGNED-SUM DIRECTION without division — to move away from / toward a cell cluster,
sign(anchor - centroid) = sign(sum_cluster (anchor - coord)) = sign(anchor*count - sum coord); no
ReduceMean/divide. Magnitude can be the cluster count. Relocating a FULL row/col line is just
Equal(iota, newpos) (no shift matrix); a cross = Or of the two.

## u8 2-zone value-tail (r148): 4461 -> 3261 (+0.313, claude-derive)
V=Einsum(input) f32 locked; ArgMax(Ri/Ci) + signed-coord branch (Sc[-18,-1]/dc/dcs + neg1 sentinel,
Where) stays f16 — bridges to the value tail ONLY via crossm (bool Or). VALUE TAIL u8: crossf=Cast
(crossm->u8), Cval16=Cast(Cval f32->u8 DIRECT colour 1..9), outV=Mul, Vp1=Add, padded=Pad. one16
DUAL-USE (Vp1 add + drs/dcs Where(.,neg1) f16) -> SPLIT one16u8 for Vp1. palp1->u8. padded 1800->
900 + 3 small. 267/267 byte-exact. CFG in scratch_u8_einsum_batch.py.

<!-- team-merge-note -->
## team-merge adoption (2026-06-16): cost 3261→2005 (+0.486 pts)
Adopted byte-exact net from `submission-from-team/` (local train+test+arc-gen exact; opset 13).
- ops: Castx7, ReduceSumx6, Equalx5, Slicex3, Subx3, ReduceMaxx3, Mulx3, Addx1, Orx1, Wherex1
- working mem by dtype: u8:1001B, f32:564B, f16:232B, bool:140B
- dominant tensor: cross_pad [1, 1, 30, 30] u8 (900B)
- optimization landed on: low-precision u8 planes; works on ~1x1 crop, Pad to 30 (output-free); reduced-channel intermediate C=1; reduction-based feature extraction
