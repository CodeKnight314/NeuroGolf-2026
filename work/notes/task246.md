# task246

<!-- team-merge-note -->
## team-merge adoption (2026-06-16): cost 13391→11104 (+0.187 pts)
Adopted byte-exact net from `submission-from-team/` (local train+test+arc-gen exact; opset 13).
- ops: Castx10, Andx5, ReduceMaxx4, CumSumx4, Slicex3, Wherex3, Sumx2, Orx1, Padx1, Equalx1
- working mem by dtype: f32:5600B, bool:2960B, u8:2500B
- dominant tensor: m3 [1, 1, 20, 20] f32 (1600B)
- optimization landed on: low-precision u8 planes; works on ~20x20 crop, Pad to 30 (output-free); reduced-channel intermediate C=1; CumSum prefix trick; reduction-based feature extraction
