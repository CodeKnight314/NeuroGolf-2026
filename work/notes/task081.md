# task081

<!-- team-merge-note -->
## team-merge adoption (2026-06-16): cost 2307→977 (+0.859 pts)
Adopted byte-exact net from `submission-from-team/` (local train+test+arc-gen exact; opset 13).
- ops: Castx5, QLinearConvx2, Slicex1, Equalx1, MaxPoolx1, Notx1, Andx1, Concatx1
- working mem by dtype: bool:392B, u8:343B, f32:196B
- dominant tensor: c8_f [1, 1, 7, 7] f32 (196B)
- optimization landed on: low-precision bool planes; works on ~7x7 crop, Pad to 30 (output-free); reduced-channel intermediate C=1
