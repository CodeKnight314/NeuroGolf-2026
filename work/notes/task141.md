# task141

<!-- team-merge-note -->
## team-merge adoption (2026-06-16): cost 7757→3187 (+0.890 pts)
Adopted byte-exact net from `submission-from-team/` (local train+test+arc-gen exact; opset 13).
- ops: ReduceSumx5, Greaterx3, Wherex3, Convx2, Mulx2, Subx2, Absx2, Equalx1, Andx1, Castx1
- working mem by dtype: f32:1528B, bool:980B
- dominant tensor: cond [1, 1, 30, 30] bool (900B)
- optimization landed on: low-precision bool planes; works on ~1x1 crop, Pad to 30 (output-free); reduced-channel intermediate C=1; Einsum/Conv value-plane collapse; reduction-based feature extraction
