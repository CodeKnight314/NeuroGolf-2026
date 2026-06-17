
# task336 — DRY PASS (claude-derive 2026-06-16, current 4746)
Net is genuine algorithm, NOT a naive-fat vein net despite CONCAT10.
memprof: total_mem 4484, no single fat tensor. Cost = ~90 small bool[1,1,10,10]
planes (100B each) from the log-doubling directional ray-spread (nodes 9-56:
4 dirs x 4 steps Pad/Slice/Or extending row_any/col_any across the 10-grid).
- Concat zeros are INTERSPERSED (ch active 0/5/8; zero 1,2,3,4,6,7,9) -> no trim win.
- value-plane collapse FAILS here: Equal(vp,palette) output [1,10,10,10] bool = 1000B
  == the Concat's out10 (1000B), and vp machinery adds ~600-800B f16. Net WORSE.
- c5_f f32[1,1,10,10]=400B is the Slice of the f32 input (one-hot ch5); structurally
  locked (can't read color-5 mask without the f32 slice). Only ~300B if demoted, but
  reductions downstream need it.
Skip: the spread is already log-optimal; cost is real connectivity machinery.

<!-- team-merge-note -->
## team-merge adoption (2026-06-16): cost 4746→3747 (+0.236 pts)
Adopted byte-exact net from `submission-from-team/` (local train+test+arc-gen exact; opset 13).
- ops: Castx10, Equalx8, ReduceMaxx6, Andx6, Wherex5, CumSumx4, Gatherx4, Orx4, Slicex1, Greaterx1
- working mem by dtype: bool:2240B, u8:660B, f32:400B, i32:400B
- dominant tensor: flip [1, 1, 30, 30] bool (900B)
- optimization landed on: low-precision bool planes; works on ~10x10 crop, Pad to 30 (output-free); reduced-channel intermediate C=1; CumSum prefix trick; reduction-based feature extraction
