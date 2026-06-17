# task157

<!-- team-merge-note -->
## team-merge adoption (2026-06-16): cost 73235→66708 (+0.093 pts)
Adopted byte-exact net from `submission-from-team/` (local train+test+arc-gen exact; opset 17).
- ops: Andx389, Wherex236, Equalx233, Castx186, Addx180, ReduceSumx155, Squeezex140, Gatherx126, Subx109, Minx82
- working mem by dtype: f16:48440B, bool:9683B, i32:6784B, f32:1020B, i64:320B
- dominant tensor: out_real_h [1, 3, 10, 15] f16 (900B)
- optimization landed on: low-precision f16 planes; works on ~1x1 crop, Pad to 30 (output-free); reduced-channel intermediate C=3; reduction-based feature extraction
