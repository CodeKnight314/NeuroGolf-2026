# task316

**Rule:** Per-column top color -> Conv prefix-rank -> 9 rank picks -> 3x3 reassembly -> one-hot -> Pad.

## f16 dtype golf (claude-derive, r157)
f32->f16+u8 (3902->3379, +0.144). LOCK: color_cols_raw=Conv(input) 2520B input-coupling. RECOVER (a) f16 rank chain via CHEAP color_col_h cast (20B, not the 2520B input plane); prefix=Conv(has_col_f16); 9 Where(hit,color_col_h,zero16). (b) u8 tail: ZERO is dual-use (Where else + Pad val) -> split a new f16 zero16 for the 9 Wheres, free ZERO to u8 for Pad; onehot_3x3->u8 (360->90). All vals<=9 int, Equal(prefix,Rk) safe.
Replica of banked net (dtype/sentinel-only, byte-exact) -> hidden-set safe.
# task316 — column-feature extractor (crop-front win)

## r210 WIN — crop-front a SPATIAL [10,1] column Conv: 3379 -> 1352 (+0.916) [claude-derive]
`scratch_task316_cropfront.py`. col_kernel Conv W=[1,10,10,1] (kernel_shape [10,1]) over input
-> color_cols_raw [1,1,21,30] f32 (2520B), but only ROW 0, cols 0..9 ([1,1,1,10] color_col) is
sliced out -> 99% computed and discarded. THE KEY TRICK for a SPATIAL conv: zero-pad the kernel
to FULL input height so an Einsum can contract the size-30 h-axis:
  Wk_full[c,h] = W[0,c,h,0] for h<10 else 0   (shape [10,30])
  color_col[q] = Einsum('nchw,ch,wq,x,p->nxpq', input, Wk_full, cropq=eye(30)[:,:10], ones1, ones1)
            = sum_{c,h<10} input[c,h,q]*W[c,h]   for q in 0..9   (== Conv output row 0). Byte-identical.
HUGE win because the discarded plane (2520B) >> added params (601) AND the net is small (ln steep).
Generalizes: spatial-conv crop-front is clean when only a FEW output rows/cols are kept (zero-pad the
kernel to the contracted axis size). Sub-700B siblings (t259/t52/t47/t288) are NET-NEGATIVE: the
[.,30] zero-padded kernel / [30,N] crop costs more params than the small memory saved. opset 17.

<!-- team-merge-note -->
## team-merge adoption (2026-06-16): cost 1352→615 (+0.788 pts)
Adopted byte-exact net from `submission-from-team/` (local train+test+arc-gen exact; opset 17).
- ops: Castx4, Convx1, Slicex1, CumSumx1, Subx1, Minx1, LessOrEqualx1, Wherex1, ScatterElementsx1, Gatherx1
- working mem by dtype: f32:120B, i32:120B, bool:110B, u8:77B, f16:40B
- dominant tensor: color_cols_raw [1, 1, 1, 30] f32 (120B)
- optimization landed on: low-precision u8 planes; works on ~3x3 crop, Pad to 30 (output-free); reduced-channel intermediate C=1; Einsum/Conv value-plane collapse; CumSum prefix trick
