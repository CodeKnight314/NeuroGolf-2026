# task227

<!-- team-merge-note -->
## team-merge adoption (2026-06-16): cost 510→391 (+0.266 pts)
Adopted byte-exact net from `submission-from-team/` (local train+test+arc-gen exact; opset 13).
- ops: Slicex2, Castx2, Orx1, Notx1, Andx1, Concatx1, Padx1
- working mem by dtype: bool:240B, f32:128B
- dominant tensor: onehot_4x4 [1, 10, 4, 4] bool (160B)
- optimization landed on: low-precision bool planes; works on ~4x4 crop, Pad to 30 (output-free)
