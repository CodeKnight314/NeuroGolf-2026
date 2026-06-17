# task094

<!-- team-merge-note -->
## team-merge adoption (2026-06-16): cost 10227→3522 (+1.066 pts)
Adopted byte-exact net from `submission-from-team/` (local train+test+arc-gen exact; opset 13).
- ops: ReduceMaxx2, Greaterx2, Slicex1, Castx1, Convx1, Orx1, Lessx1, Andx1, Padx1, Wherex1
- working mem by dtype: bool:1605B, f16:960B, f32:900B
- dominant tensor: ch1_f [1, 1, 15, 15] f32 (900B)
- optimization landed on: low-precision bool planes; works on ~15x15 crop, Pad to 30 (output-free); reduced-channel intermediate C=1; Einsum/Conv value-plane collapse; reduction-based feature extraction
