# task 236 — derive log (2026-06-11)

## Rule (verified 267/267)
9x4: top 4 rows marks in 1, bottom 4 (below 4s divider) in 2.
output = 3 where EXACTLY ONE half is marked (XOR).

## New net (449, 18.89 pts, +0.36 vs 641) — opset 14, 5 ops + Pad
Peer floor 430 NOT beaten (close): XOR needs one normalize op beyond the
347/026 form — Sub gives {-1,0,1}, Abs folds to {0,1}, then palette-Equal.
Tried and rejected: Add+mod2 tricks (3 tensors vs Abs's 2), bool Xor op
(re-assembling ch0 costs more than it saves), strided-conv fusion (60-param
kernel > 12-param slices). If anyone finds a 2-op XOR in value space,
~20 more is available here.

Build: scratch_task236_xor.py (repo root).
