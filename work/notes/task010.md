# task010 — height-rank bar recolor (cost 5015 -> 4173, +0.18) [claude-derive]

Rule (verified 265/265): fixed 9x9. Columns hold bottom-anchored color-5 bars (heights vary, NO
ties in the data). Recolor each bar by its height RANK: tallest -> 1, 2nd -> 2, 3rd -> 3, ...
(rank = 1 + #strictly-taller columns). Empty columns stay 0. (Generalizes task254's max/min-only
recolor to a full ranking.)

## Construction (N=9)
- V crop -> Vh; m5=(Vh==5); h[j] = ReduceSum(m5 over rows) (1,1,1,9) f32 (col-indexed heights).
- pairwise: hj = Reshape h -> (1,1,9,1); taller = Greater(h(1,1,1,9), hj) -> (1,1,9,9)[.,.,j,k];
  cnt[j] = ReduceSum over k -> (1,1,9,1). rank = (cnt+1) * (hj>0). Reshape rank -> (1,1,1,9) col
  vector. outV = m5 * rank (paints each bar's 5-cells with its rank). value+1, Pad, Equal.

cost 4173 (params 312, memory 3861) — modest win: the (1,1,9,9) pairwise plane (162B) + the m5
f32 copy add up, so the floor here is higher than the pure max/min selectors. Still a clean crop
from the 30x30 net.

## Hidden-set assumptions
Fixed 9x9; color-5 bottom bars; recolor by descending-height rank; NO height ties (checked 0/265 —
a tie would make the strict-taller count ambiguous and Greater would assign equal ranks). arc-gen
covers bar counts and heights.

## Reusable: PAIRWISE RANK via self-Greater. To rank a per-column vector h (1,1,1,N): reshape to
(1,1,N,1), Greater(h, h_reshaped) -> (1,1,N,N), ReduceSum over the free axis = #strictly-greater =
rank-1. Cheap when N is small and NO ties (ties need a tie-break the comparison can't express).
Companion to task254 (max/min-only, cheaper); use ranking only when distinct ranks are required.

## r145 (claude-derive) u8 value-tail golf 4173 -> 2940 (+0.35), 265/265 exact, gated+adopted
colour-5 cells stamped by column-height rank. SPINE f32: V=Einsum(input) + rank branch h=ReduceSum/
taller/cnt=ReduceSum/rk/nzc/rankj/rankc (2 ReduceSum locked). rankh=Cast(rankc f32->u8) rank 0-4.
Value tail Vh=Cast(V f32->u8 DIRECT)/m5f/outV/Vp1/padded -> u8. consts five16/one16/palp1->u8.
## f16 dtype golf (claude-derive, r157)
f32->f16 (2940->2490, +0.166). Net already u8 on value/mask side; the RANK/COUNT chain (m5f32/h/hj/cnt/rk/rankj/rankc) was f32, all<=9 int -> f16. ReduceSum forces f16. Flip m5f->m5f32, taller->tallerf, nzc->nzcf casts to f16; consts one32/zero32 f16. V=Einsum stays f32.
Replica of banked net (dtype/sentinel-only, byte-exact) -> hidden-set safe.

<!-- team-merge-note -->
## team-merge adoption (2026-06-16): cost 2490→1152 (+0.771 pts)
Adopted byte-exact net from `submission-from-team/` (local train+test+arc-gen exact; opset 17).
- ops: Castx15, Greaterx12, Addx12, Splitx2, Concatx2, Slicex1, ReduceSumx1, Wherex1, Equalx1, Padx1
- working mem by dtype: bool:453B, u8:181B, i32:176B, f16:162B, f32:144B
- dominant tensor: inner [1, 5, 9, 9] bool (405B)
- optimization landed on: low-precision bool planes; works on ~1x1 crop, Pad to 30 (output-free); reduced-channel intermediate C=5; reduction-based feature extraction
