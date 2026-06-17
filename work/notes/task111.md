# task111

<!-- team-merge-note -->
## team-merge adoption (2026-06-16): cost 797→720 (+0.102 pts)
Adopted byte-exact net from `submission-from-team/` (local train+test+arc-gen exact; opset 17).
- ops: Addx3, Einsumx2, ArgMaxx2, Reshapex2, Concatx2, Subx1, Slicex1, Padx1
- working mem by dtype: f32:600B, i64:96B
- dominant tensor: crop_f32 [1, 10, 3, 3] f32 (360B)
- optimization landed on: works on ~1x1 crop, Pad to 30 (output-free); Einsum/Conv value-plane collapse; reduction-based feature extraction
