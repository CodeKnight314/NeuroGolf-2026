# task262

<!-- team-merge-note -->
## team-merge adoption (2026-06-16): cost 562→352 (+0.468 pts)
Adopted byte-exact net from `submission-from-team/` (local train+test+arc-gen exact; opset 13).
- ops: Slicex1, ArgMaxx1, Squeezex1, Gatherx1, Unsqueezex1, Expandx1, OneHotx1, Padx1
- working mem by dtype: f16:180B, i32:60B, i64:48B, f32:36B
- dominant tensor: onehot_3x3 [1, 10, 3, 3] f16 (180B)
- optimization landed on: low-precision f16 planes; works on ~3x3 crop, Pad to 30 (output-free); reduction-based feature extraction
