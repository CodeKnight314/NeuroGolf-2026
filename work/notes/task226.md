
## r150 u8 value-mass golf (claude-derive) — 4759 -> 3330 (+0.40)
Frame/separator fill on 10x10. The CumSum/ReduceSum spine (row/col separators) is ALL small
reduced tensors -> KEPT f16 (incl. f16 CumSum, which ORT runs fine here). u8'd the BIG value/mask
mass: bg__h16, 3 Where fill-rects, fill1/2/3, fill_any_sum/clip, bg_out, out10 [1,6,10,10] 1200B.
SPLITS: c5 -> c5__h16 f16 (row/col ReduceSum) + c5u u8 (out10 channel); zero -> zero f16 (Equal vs
f16 row_cum/col_cum) + zerou u8 (Where-else/Greater/Pad cval). Sum(fill1,fill2,fill3) is float-only
-> two u8 Adds. 133/133 byte-exact. NOTE: f16 CumSum WORKS in this ORT (banked net uses it) -
the "CumSum f16 FAIL" footgun applies to CASTING a value-plane chain THROUGH CumSum, not to small
reduced separator tensors that are already f16.

<!-- team-merge-note -->
## team-merge adoption (2026-06-16): cost 3330→2976 (+0.112 pts)
Adopted byte-exact net from `submission-from-team/` (local train+test+arc-gen exact; opset 17).
- ops: Andx7, Equalx6, Slicex4, Castx4, ReduceSumx4, ReduceMinx2, CumSumx2, Orx2, Notx1, Concatx1
- working mem by dtype: bool:1860B, f32:880B, f16:108B
- dominant tensor: out6 [1, 6, 10, 10] bool (600B)
- optimization landed on: low-precision bool planes; works on ~1x1 crop, Pad to 30 (output-free); reduced-channel intermediate C=6; CumSum prefix trick; reduction-based feature extraction
