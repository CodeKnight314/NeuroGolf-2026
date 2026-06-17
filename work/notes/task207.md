# task207

<!-- team-merge-note -->
## team-merge adoption (2026-06-16): cost 1811→928 (+0.669 pts)
Adopted byte-exact net from `submission-from-team/` (local train+test+arc-gen exact; opset 13).
- ops: Castx8, Equalx6, Orx6, Slicex4, Convx4, Andx4, ReduceSumx4, LessOrEqualx3, Wherex3, Minx2
- working mem by dtype: f32:704B, bool:103B, f16:44B, u8:28B
- dominant tensor: quad3_oh [1, 10, 2, 2] f32 (160B)
- optimization landed on: low-precision u8 planes; works on ~1x1 crop, Pad to 30 (output-free); Einsum/Conv value-plane collapse; reduction-based feature extraction
