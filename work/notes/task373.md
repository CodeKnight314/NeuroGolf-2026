# task373

<!-- team-merge-note -->
## team-merge adoption (2026-06-16): cost 513→234 (+0.785 pts)
Adopted byte-exact net from `submission-from-team/` (local train+test+arc-gen exact; opset 16).
- ops: Slicex1, Castx1, Gatherx1, Concatx1, Padx1
- working mem by dtype: u8:144B, f32:72B
- dominant tensor: r [1, 9, 2, 6] u8 (108B)
- optimization landed on: low-precision u8 planes; works on ~2x2 crop, Pad to 30 (output-free); reduced-channel intermediate C=9
