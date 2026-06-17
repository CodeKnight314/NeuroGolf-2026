# task299

<!-- team-merge-note -->
## team-merge adoption (2026-06-16): cost 1706→794 (+0.765 pts)
Adopted byte-exact net from `submission-from-team/` (local train+test+arc-gen exact; opset 13).
- ops: Wherex3, Slicex2, ReduceMaxx2, Castx2, Equalx1, Padx1
- working mem by dtype: bool:372B, f32:336B, u8:48B
- dominant tensor: onehot6 [1, 10, 6, 6] bool (360B)
- optimization landed on: low-precision bool planes; works on ~6x6 crop, Pad to 30 (output-free); reduction-based feature extraction
