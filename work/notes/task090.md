# task090

<!-- team-merge-note -->
## team-merge adoption (2026-06-16): cost 61418→6917 (+2.184 pts)
Adopted byte-exact net from `submission-from-team/` (local train+test+arc-gen exact; opset 17).
- ops: Mulx137, Addx124, Slicex121, Maxx121, Relux8, Castx5, Convx5, ReduceMaxx4, Minx4, Subx4
- working mem by dtype: f16:4974B, bool:1213B, f32:600B
- dominant tensor: maskb [1, 1, 30, 30] bool (900B)
- optimization landed on: low-precision f16 planes; works on ~1x1 crop, Pad to 30 (output-free); reduced-channel intermediate C=1; Einsum/Conv value-plane collapse; reduction-based feature extraction
