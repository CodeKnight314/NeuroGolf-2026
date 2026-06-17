# task050

<!-- team-merge-note -->
## team-merge adoption (2026-06-16): cost 9025→5070 (+0.577 pts)
Adopted byte-exact net from `submission-from-team/` (local train+test+arc-gen exact; opset 17).
- ops: Wherex5, Greaterx3, Lessx3, Andx3, ReduceMinx2, ReduceMaxx2, Slicex1, Orx1, Padx1
- working mem by dtype: bool:3150B, u8:960B, f32:900B
- dominant tensor: ch8_f [1, 1, 15, 15] f32 (900B)
- optimization landed on: low-precision bool planes; works on ~15x15 crop, Pad to 30 (output-free); reduced-channel intermediate C=1; reduction-based feature extraction
