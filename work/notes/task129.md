# task129

<!-- team-merge-note -->
## team-merge adoption (2026-06-16): cost 466→206 (+0.816 pts)
Adopted byte-exact net from `submission-from-team/` (local train+test+arc-gen exact; opset 13).
- ops: ReduceSumx1, ArgMaxx1, OneHotx1, Castx1, Expandx1, Padx1
- working mem by dtype: u8:100B, f32:80B, i64:8B
- dominant tensor: ff_small [1, 10, 3, 3] u8 (90B)
- optimization landed on: low-precision u8 planes; works on ~1x1 crop, Pad to 30 (output-free); reduction-based feature extraction
