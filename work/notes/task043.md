# task043

<!-- team-merge-note -->
## team-merge adoption (2026-06-16): cost 1234→1091 (+0.123 pts)
Adopted byte-exact net from `submission-from-team/` (local train+test+arc-gen exact; opset 13).
- ops: Slicex2, Castx2, Padx2, Andx1, Wherex1
- working mem by dtype: bool:978B, f32:72B
- dominant tensor: cond [1, 1, 30, 30] bool (900B)
- optimization landed on: low-precision bool planes; works on ~9x9 crop, Pad to 30 (output-free); reduced-channel intermediate C=1
