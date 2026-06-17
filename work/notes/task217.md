# task217 — fractal / Kronecker self-stamp (12085 -> 2122, +1.74, claude-derive)
266/266. `scratch_task217_fractal.py`. All grids 9x9 -> N=9.

## Rule (numpy 266/266)
Input = ONE 3x3 pattern P placed anywhere in a 9x9 grid (P = the 3x3 block anchored at the
top-left of the nonzero bbox). Output (9x9) = fractal: block (i,j) gets a copy of P iff P[i,j]!=0,
else empty. OUT[3i+a, 3j+b] = (P[i,j]!=0) * P[a,b] = Kron(mask, P), mask=P!=0.

## ONNX (Kron via one Einsum; 2122 = 321p + 1801m, opset 14)
- V = Einsum-crop value plane (1,1,9,9).
- bbox top-left r0,c0 via single-axis occupancy (rowfg/colfg = Einsum "nkij,ck,pi->ncp" w_fg) ->
  Greater -> ArgMax (first occupied). Reshape r0,c0 -> (1,), Concat -> starts(2,); ends=starts+3.
- extract P = Slice(V, starts, ends, axes=[2,3]) -> (1,1,3,3) [DYNAMIC starts/ends are legal Slice
  inputs]. Reshape -> (3,3) f16; mask = Greater(P,.5).
- KRON: Einsum("ij,ab->iajb", maskf, Pf) -> (3,3,3,3); Reshape -> (1,1,9,9). The (i,a,j,b)->(9,9)
  reshape lands exactly at row=3i+a, col=3j+b (row-major). Equal vs pal -> oh (1,10,9,9); Pad->30.

## Reusable: FRACTAL/KRON = Einsum("ij,ab->iajb", blockmask, P).reshape(KM,LN). DYNAMIC-SLICE a
## data-located sub-block: ArgMax bbox corner -> Concat to starts(rank-1 i64) -> Slice inputs.

## Hidden assumptions: grids 9x9; pattern is 3x3 (output always 9x9 = 3x3 blocks); P anchored at
nonzero-bbox top-left (a 3x3 window from there captures the motif incl internal zeros).

<!-- team-merge-note -->
## team-merge adoption (2026-06-16): cost 2122→1720 (+0.210 pts)
Adopted byte-exact net from `submission-from-team/` (local train+test+arc-gen exact; opset 13).
- ops: Reshapex5, Castx3, ReduceMaxx2, Andx2, Slicex1, Lessx1, Greaterx1, Wherex1, Padx1
- working mem by dtype: u8:1000B, f32:364B, bool:290B
- dominant tensor: onehot9 [1, 10, 9, 9] u8 (810B)
- optimization landed on: low-precision u8 planes; works on ~1x1 crop, Pad to 30 (output-free); reduction-based feature extraction
