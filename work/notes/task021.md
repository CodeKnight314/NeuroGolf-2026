# task021

<!-- team-merge-note -->
## team-merge adoption (2026-06-16): cost 4994→3797 (+0.274 pts)
Adopted byte-exact net from `submission-from-team/` (local train+test+arc-gen exact; opset 12).
- ops: ReduceSumx7, Andx4, Equalx3, Gatherx2, Greaterx2, Castx2, LessOrEqualx2, ArgMaxx1
- working mem by dtype: f32:2920B, bool:550B, i32:248B, i64:8B
- dominant tensor: row_counts [1, 10, 30, 1] f32 (1200B)
- optimization landed on: works on ~1x1 crop, Pad to 30 (output-free); reduction-based feature extraction
