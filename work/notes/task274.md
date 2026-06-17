# task274

<!-- team-merge-note -->
## team-merge adoption (2026-06-16): cost 2259→1385 (+0.489 pts)
Adopted byte-exact net from `submission-from-team/` (local train+test+arc-gen exact; opset 13).
- ops: Convx2, Squeezex2, Slicex2, Subx2, Greaterx1, Castx1, ArgMaxx1, Gatherx1
- working mem by dtype: f32:312B, i32:240B, i64:72B, bool:60B
- dominant tensor: pres [1, 2, 30, 1] i32 (240B)
- optimization landed on: works on ~1x1 crop, Pad to 30 (output-free); reduced-channel intermediate C=2; Einsum/Conv value-plane collapse; reduction-based feature extraction
