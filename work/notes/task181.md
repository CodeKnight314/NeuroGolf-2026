# task181

<!-- team-merge-note -->
## team-merge adoption (2026-06-16): cost 1194→886 (+0.298 pts)
Adopted byte-exact net from `submission-from-team/` (local train+test+arc-gen exact; opset 13).
- ops: Slicex4, Concatx3, Greaterx2, Andx2, Wherex2, Gatherx1, Equalx1, Padx1
- working mem by dtype: bool:641B, u8:108B, f32:72B
- dominant tensor: onehot [1, 10, 6, 9] bool (540B)
- optimization landed on: low-precision bool planes; works on ~1x1 crop, Pad to 30 (output-free)
