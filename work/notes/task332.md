# task332

<!-- team-merge-note -->
## team-merge adoption (2026-06-16): cost 7288→1590 (+1.522 pts)
Adopted byte-exact net from `submission-from-team/` (local train+test+arc-gen exact; opset 13).
- ops: Greaterx2, Andx2, Slicex1, ReduceMaxx1, CumSumx1, Modx1, Lessx1, Padx1, Wherex1
- working mem by dtype: bool:1080B, f32:480B
- dominant tensor: flip [1, 1, 30, 30] bool (900B)
- optimization landed on: low-precision bool planes; works on ~20x20 crop, Pad to 30 (output-free); reduced-channel intermediate C=1; CumSum prefix trick; reduction-based feature extraction
