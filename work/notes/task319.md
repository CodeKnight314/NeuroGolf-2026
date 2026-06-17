# task319

<!-- team-merge-note -->
## team-merge adoption (2026-06-16): cost 33508→23297 (+0.363 pts)
Adopted byte-exact net from `submission-from-team/` (local train+test+arc-gen exact; opset 12).
- ops: Reshapex10, Castx9, Wherex6, ReduceMaxx6, ArgMaxx5, Equalx4, Gatherx4, Squeezex3, Convx3, Greaterx3
- working mem by dtype: f16:15244B, f32:3704B, bool:2992B, u8:1000B, i64:240B
- dominant tensor: g [1, 3, 30, 30] f16 (5400B)
- optimization landed on: low-precision f16 planes; works on ~1x1 crop, Pad to 30 (output-free); reduced-channel intermediate C=3; Einsum/Conv value-plane collapse; reduction-based feature extraction
