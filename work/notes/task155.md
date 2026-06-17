# task155

<!-- team-merge-note -->
## team-merge adoption (2026-06-16): cost 704→435 (+0.481 pts)
Adopted byte-exact net from `submission-from-team/` (local train+test+arc-gen exact; opset 13).
- ops: Subx2, ReduceMaxx1, ReduceSumx1, Greaterx1, Castx1, Wherex1, Gatherx1
- working mem by dtype: i32:248B, f32:124B, bool:30B
- dominant tensor: idx [30] i32 (120B)
- optimization landed on: reduction-based feature extraction
