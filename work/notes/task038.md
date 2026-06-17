# task038

<!-- team-merge-note -->
## team-merge adoption (2026-06-16): cost 1177→839 (+0.339 pts)
Adopted byte-exact net from `submission-from-team/` (local train+test+arc-gen exact; opset 13).
- ops: Slicex1, Castx1, Convx1, Relux1, ReduceSumx1, Greaterx1, Notx1, Concatx1, Padx1
- working mem by dtype: f16:420B, f32:324B, bool:60B
- dominant tensor: wc_c1f [1, 1, 9, 9] f32 (324B)
- optimization landed on: low-precision f16 planes; works on ~1x1 crop, Pad to 30 (output-free); reduced-channel intermediate C=1; Einsum/Conv value-plane collapse; reduction-based feature extraction
