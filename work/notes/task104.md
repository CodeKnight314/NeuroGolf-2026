# task104

<!-- team-merge-note -->
## team-merge adoption (2026-06-16): cost 2224→1747 (+0.241 pts)
Adopted byte-exact net from `submission-from-team/` (local train+test+arc-gen exact; opset 11).
- ops: Mulx4, Slicex3, Subx3, ReduceMaxx2, Concatx2, Reshapex2, Castx1, MatMulx1, Padx1
- working mem by dtype: f16:1196B, f32:36B
- dominant tensor: out_4ch [1, 4, 9, 9] f16 (648B)
- optimization landed on: low-precision f16 planes; works on ~1x1 crop, Pad to 30 (output-free); reduced-channel intermediate C=4; reduction-based feature extraction
