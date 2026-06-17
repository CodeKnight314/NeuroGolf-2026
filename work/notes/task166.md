# task166 — fill 8s-bbox zeros with 2 (cost 5739, was 11961, +0.73) [claude-derive]

Rule: 0-cells inside the nonzero (8s) bounding box -> 2; colors always
8 base / 2 fill. 266/266.

Net (12 nodes, 39 params): m2 = Greater(Einsum("bchw,c,efhg,ijkw->bhw",
input, e0, rin4, cin4), 0.5) — one einsum folds [cell==0]*[row in
bbox]*[col in bbox]; its (1,30,30) f32 plane is the ONLY 2-D tensor.
rin/cin = Mul of two directional MaxPool running-maxes on the RAW
occupancy counts (no Greater/Cast normalization needed — the einsum
ends in a >0.5 test, and counts are >=1 inside). (1,30,30) rank-3 cond
broadcasts fine against (1,10,30,30) in the free output
Where(m2, onehot2, input).
