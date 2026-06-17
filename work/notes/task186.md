# task186

<!-- team-merge-note -->
## team-merge adoption (2026-06-16): cost 360→351 (+0.025 pts)
Adopted byte-exact net from `submission-from-team/` (local train+test+arc-gen exact; opset 10).
- ops: Castx2, Subx2, Slicex1, ReduceSumx1, Gatherx1, Unsqueezex1, Concatx1, Padx1
- working mem by dtype: f16:256B, f32:36B, i32:4B
- dominant tensor: small_out [1, 10, 3, 3] f16 (180B)
- optimization landed on: low-precision f16 planes; works on ~3x3 crop, Pad to 30 (output-free); reduction-based feature extraction
