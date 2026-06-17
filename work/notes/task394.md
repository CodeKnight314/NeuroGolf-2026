# task394 — DRY PASS (current 4753, my best design ~4400, gain ~0.08)

Rule (verified 266/266 numpy): periodic pattern (periods p,q in {1,2,3},
combos (1,1),(1,2),(2,1),(2,2),(3,3)), grids 4x4..7x7 SQUARE, one rectangular
0-hole <=3x3; output = missing patch (hh x hw) at origin.

Reconstruction that works 266/266: sr0=(hr+a) mod p; if sr0 in hole rows,
jump sr0 += p*ceil((hr+hh-sr0)/p) (never exits grid — verified); a row-safe
source makes the column choice free: sc=(hc+b) mod q. Plain top-left-tile
mod fails 58/266 (hole overlaps the tile). Adjacent-block copy fails 49/266.

Why dry: period detection needs Conv(input,input) autocorr + hole-corrected
expected-match-count thresholds (~900B), hole bbox via e0-kernel Convs
(~840), 9 dynamic per-cell Slices + concats (~1.4K), src arithmetic (~550)
=> ~4.4K vs current 4753. Floor 2267 looks class-derived, not achievable
with the genuinely-needed machinery. Skip unless someone finds a cheaper
period read.

<!-- team-merge-note -->
## team-merge adoption (2026-06-16): cost 4753→4334 (+0.092 pts)
Adopted byte-exact net from `submission-from-team/` (local train+test+arc-gen exact; opset 10).
- ops: Castx10, Addx10, Unsqueezex8, Modx7, Reshapex4, Subx4, ReduceSumx3, Greaterx3, Lessx3, Mulx3
- working mem by dtype: f32:3908B, i64:368B, bool:26B
- dominant tensor: inp7 [1, 10, 7, 7] f32 (1960B)
- optimization landed on: low-precision bool planes; works on ~3x3 crop, Pad to 30 (output-free); reduction-based feature extraction
