# task305

<!-- team-merge-note -->
## team-merge adoption (2026-06-16): cost 3952→1526 (+0.952 pts)
Adopted byte-exact net from `submission-from-team/` (local train+test+arc-gen exact; opset 13).
- ops: ReduceMaxx2, Mulx1, Castx1, Modx1, Padx1, Equalx1
- working mem by dtype: u8:1157B, f32:84B
- dominant tensor: idx_pad [1, 1, 30, 30] u8 (900B)
- optimization landed on: low-precision u8 planes; works on ~1x1 crop, Pad to 30 (output-free); reduced-channel intermediate C=1; reduction-based feature extraction
