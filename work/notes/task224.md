# task224

<!-- team-merge-note -->
## team-merge adoption (2026-06-16): cost 10302→6494 (+0.461 pts)
Adopted byte-exact net from `submission-from-team/` (local train+test+arc-gen exact; opset 13).
- ops: ReduceMaxx5, Wherex5, Equalx5, Andx4, Orx3, Slicex2, Greaterx2, ReduceMinx2, Addx2, Subx2
- working mem by dtype: f32:3276B, bool:3130B
- dominant tensor: rowpres [1, 10, 30, 1] f32 (1200B)
- optimization landed on: works on ~1x1 crop, Pad to 30 (output-free); reduction-based feature extraction
