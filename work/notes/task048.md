# task048 — 8-bridge connectivity (cost 4603, was 5349, +0.15) [claude-derive]

Rule: two 2x2 blocks of 2s + scattered 8s; output 1x1 = 8 iff the blocks are
connected by a 4-conn path of 8s. Verified 270/270 (4-conn and 8-conn both
fit the data; chose 4-conn, max BFS depth 8, grids <= 8x8).

Net (opset 14, 72 params; scratch_task048_bridge.py): crop ch2/ch8 to 8x8
f16; block A = 2x2 band at the first 2-cell (ArgMax of row profile, then
ArgMax of THAT ROW ONLY — searching a 2-row band grabs the wrong block when
B starts one row lower and left); B = ch2 - A. Flood s' = Min(Conv(s,
cross3x3 WITH CENTER 1), ch8) x11 — gate folded into Min (2 ops, 256B per
step); center weight must be 1 or the flood is non-monotone and 2-cell paths
oscillate. Hit = ReduceMax(dilate(s) * B) > 0; answer = e0 + (e8-e0)*hit;
free Pad.
