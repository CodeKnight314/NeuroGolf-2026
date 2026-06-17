# task176

<!-- team-merge-note -->
## team-merge adoption (2026-06-16): cost 7920→1249 (+1.847 pts)
Adopted byte-exact net from `submission-from-team/` (local train+test+arc-gen exact; opset 13).
- ops: ReduceMaxx1, Castx1, Andx1, Padx1, Wherex1
- working mem by dtype: bool:1020B, f32:120B
- dominant tensor: mask [1, 1, 30, 30] bool (900B)
- optimization landed on: low-precision bool planes; reduced-channel intermediate C=1; reduction-based feature extraction
