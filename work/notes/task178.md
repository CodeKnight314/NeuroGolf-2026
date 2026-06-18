# task178 — 2-D run-length dedup (BUILT claude-derive, 13656 -> 5106, +0.98)

FIXED-class? No: grids 1x4..14x13, samesize, colors {1..9} (NO color 0; 0 == off-grid).
Verified 268/268 (tmp/mirror178.py). Built scratch_task178_dedup.py -> solved_onnx/task178.onnx.

## RULE (268/268)
The grid is EITHER all-rows-uniform (every row a single repeated color) OR all-cols-uniform
(every col a single color); never both (0 degenerate cases). Output = collapse consecutive
duplicate stripes:
  - rows_uniform  (138 ex): take the column of row-colors (c_0..c_{H-1}), dedup consecutive
    duplicates -> Mx1 COLUMN output.
  - cols_uniform  (130 ex): take the row of col-colors (d_0..d_{W-1}), dedup -> 1xM ROW output.
M (output length) = 3..5 across all examples.

## WIN ANGLE (beats 3 prior DRY passes that built fat 2-D IV planes + Pad, floored ~11K)
NEVER build the 2-D grid value plane. The whole task is 1-D in disguise. Crop ONLY two 1-D
value vectors: colPat = X[:,0] (col 0) and rowPat = X[0,:] (row 0), each (1,14), via 4-operand
einsum 'nchw,c,ih,w->ni' (channel-value weights + eye crop + a [1,0,..] selector). No (1,14,14)
plane ever exists.

ORIENTATION by RUN-COUNT (no masked 2-D discriminator): the WRONG orientation's pattern is the
constant stripe -> dedups to a SINGLE run; the RIGHT one has M>=2 runs. So
  flag (=rows_uniform) = runsCol > runsRow,  runs = ReduceSum(isStart).
isStart[j] = ingrid[j] & (pat[j] != pat[j-1])  (j=0 auto-start: shift-0 vs value>=1).
Select chosenPat / chosenStart by flag (f16 arithmetic select), THEN dedup ONCE.

COMPACTION via a single 14x14 selection matrix:
  destIdx = CumSum(isStart) - 1;  S[i,j] = isStart[i] * (destIdx[i]==j);  yn = chosenPat @ S.
(yn[j] = value of the j-th run; out-of-range j get 0 because no start maps there.)

PLACEMENT + tail entirely in UINT8 (values are small ints 0..9):
  trow = e0col(1,1,N,1) * ynRow(1,1,1,N)  -> row0 = yn   (broadcast Mul, not einsum)
  tcol = ynCol(1,1,N,1) * e0row(1,1,1,N)  -> col0 = yn
  outval = flU*tcol + (1-flU)*trow
  VALUE+1 re-onehot (avoids sentinel): ovp1 = outval + (outval>0); off-grid stays 0; Pad with 0;
  output = Equal(padded(1,1,30,30 u8), pal=arange(1,11)) -> channel c lights iff value==c (free).

## WHY CHEAP (5106 = 736p + 4370m): no 2-D color plane, no 2-D value plane. Only a (1,1,30,30)
u8 pad (900), two (14,14) f16 matrices for the ONE dedup (eqM+S=784), and ~7 (1,1,14,14) UINT8
planes (196 each) for placement+tail. Everything geometric is on (1,14) vectors (28B). The uint8
placement (broadcast Mul) + value+1 tail halved what would be f16 planes.

## REUSABLE PRIMITIVES (added to findings.md)
- ORIENTATION-BY-RUNCOUNT: for "dedup rows OR cols" tasks, don't detect which axis is uniform
  with a masked 2-D scan; just dedup BOTH 1-D edge vectors and pick the one with more runs (the
  wrong axis collapses to 1 run). One scalar compare, no 2-D plane.
- 1-D STREAM COMPACTION via selection matrix: S[i,j]=isStart[i]*(CumSum(isStart)[i]-1==j); out =
  values @ S. Pure opset-14 (CumSum + Equal + Mul + Einsum), no Loop/Scan/NonZero.
- VALUE+1 RE-ONEHOT (no sentinel): when color 0 is absent, store v+1 in on-cells / 0 in off-cells,
  Pad 0, Equal(pal=arange(1,11)). Drops the whole 99-sentinel chain; channel c <-> value c exactly.
- UINT8 PLACEMENT via broadcast Mul: outer products e0(1,1,N,1)*yn(1,1,1,N) for row/col placement
  in uint8 (half the bytes of f16) when values are small ints; orientation select also uint8.

## HIDDEN-SET ASSUMPTIONS: exactly one of rows/cols uniform (never both, never neither); grids
<= 14 in each dim (N=14 frame = arc-gen max over 268); no color 0. Principled (geometric dedup,
no fit). 178 is NOT a WALL task. All 268 local conform.

<!-- team-merge-note -->
## team-merge adoption (2026-06-16): cost 5106→2989 (+0.535 pts)
Adopted byte-exact net from `submission-from-team/` (local train+test+arc-gen exact; opset 13).
- ops: Slicex6, Castx6, Padx5, Equalx5, Andx4, Wherex3, Convx2, Notx2, CumSumx2, ReduceSumx2
- working mem by dtype: f32:1568B, bool:671B, f16:666B
- dominant tensor: col_line [1, 10, 15, 1] f32 (600B)
- optimization landed on: low-precision f16 planes; works on ~1x1 crop, Pad to 30 (output-free); Einsum/Conv value-plane collapse; CumSum prefix trick; reduction-based feature extraction

<!-- claude-derive tick52 -->
## claude-derive adoption (2026-06-17): cost 2877 → 2261 (+0.2409 pts)
EINSUM-CROP fusion (col path). Net already fused the ROW path via
`Einsum('ncHW,kc,hH,wW->nkhw', input, cf178_w, cf178_eyeH[1,30], cf178_eyeW[15,30])`. The COLUMN
path still did `Slice(input)->col_line [1,10,15,1] f32 (600B) -> Conv(color_kernel)`. Converted
to the SAME Einsum, REUSING existing eyes (H=15 rows -> cf178_eyeW, W=1 col -> cf178_eyeH):
`Einsum(input, cf178_w, cf178_eyeW, cf178_eyeH) -> col_scalar_f [1,1,15,1]`. Zero new params;
dropped the 600B f32 one-hot crop + color_kernel + slice inits. 268/268 byte-exact.
