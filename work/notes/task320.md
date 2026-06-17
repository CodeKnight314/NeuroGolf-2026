# task320

<!-- team-merge-note -->
## team-merge adoption (2026-06-16): cost 3013→1967 (+0.426 pts)
Adopted byte-exact net from `submission-from-team/` (local train+test+arc-gen exact; opset 13).
- ops: Slicex1, Greaterx1, CumSumx1, ReduceSumx1, Mulx1, LessOrEqualx1, Andx1, Padx1, Wherex1
- working mem by dtype: bool:1164B, f32:768B
- dominant tensor: mask30 [1, 1, 30, 30] bool (900B)
- optimization landed on: low-precision bool planes; works on ~8x8 crop, Pad to 30 (output-free); reduced-channel intermediate C=1; CumSum prefix trick; reduction-based feature extraction
