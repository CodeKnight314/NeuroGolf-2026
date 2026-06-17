# task371

<!-- team-merge-note -->
## team-merge adoption (2026-06-16): cost 4472→3230 (+0.325 pts)
Adopted byte-exact net from `submission-from-team/` (local train+test+arc-gen exact; opset 13).
- ops: ReduceMaxx4, Mulx4, Subx4, Addx4, Lessx4, ReduceMinx2, Divx2, Absx2, Andx2, Slicex1
- working mem by dtype: f32:1600B, bool:1544B
- dominant tensor: plus30 [1, 1, 30, 30] bool (900B)
- optimization landed on: works on ~1x1 crop, Pad to 30 (output-free); reduced-channel intermediate C=1; reduction-based feature extraction
