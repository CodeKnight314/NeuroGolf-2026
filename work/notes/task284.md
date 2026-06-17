# task284 — facing claws (SOLVED r50 session: 62853 -> 42750, +0.39)
## r189 F16→U8 DEMOTE (lever L): 42690→30745, +0.328 BANKED. 5 elementwise Max were the only
## u8-blocker → Max(a,b)=Where(Greater(a,b),a,b); f16 body is colors 0-9 → u8. Byte-identical
## (266/266 DISABLE_ALL). Tool /tmp/u8_demote.py. Floored now. See findings lever (L).

RULE (read off the banked 125-node graph): two colored dots sharing a
row (or column). half = (dist-2)//2; near wall = near dot + half;
far wall = near wall + 3. Each dot grows a claw toward the other in
its own color: stem (dot -> its wall), 5-wide crossbar at the wall
(+-2 perpendicular), 2-cell hooks on the outer rows/cols pointing
inward. OUTPUT = claws only (stems cover the dots; rest 0).

ONNX (42750 = 127p + 42.6Km, scratch_task284_claws.py): bbox extremes
via binarized ArgMax fwd/rev; dot colors via double-Gather scalars;
walls via int scalar arith ((d-2)//2 replaces banked's 30-entry
half_bank LUT); VALUE-CARRYING VECTORS: per geometric term, the col
(row) condition vectors of BOTH arms are scaled by their dot color
and summed BEFORE the outer product -> one f16 plane per term (3 per
orientation) instead of per-arm bool masks + uint8 Where chain +
int64 ArgMax label planes. Max-combine (overlaps are same-color);
orientation gates same_row/same_col; V3 = V2*Occ + Occ, pal-Equal.

## r208 WIN — lever P2 strip-rebuild the occupancy plane: 30745 -> 27435 (+0.1139) [claude-derive]
`scratch_task284_p2strip.py`. memprof showed two f32 [1,1,30,30] readers (3600B ea) dominating after the
r189 u8 demote. t13=Conv(input, arange[0..9]) = the VALUE plane (per-cell color) — genuinely reader-walled
(not separable), LEFT. t15=Conv(input, ones[1..1]) = the OCCUPANCY plane (sum over the one-hot channels =
exactly 1 at every in-grid cell, 0 in the zero-pad); its SOLE consumer was Cast->u8 (t16). Since an ARC
grid is ALWAYS a solid origin rectangle, occupancy is SEPARABLE: in_grid[r,c]=row_present[r]&col_present[c].
Rebuilt t16 = Mul(Cast(ReduceMax(input,[1,3])->u8), Cast(ReduceMax(input,[1,2])->u8)) — two 120B f32 strips
+ tiny u8 casts instead of the 3600B full plane. Byte-identical on EVERY valid one-hot (266/266), so
hidden-safe despite the variable grid. t13 (value plane) still f32-walled; net likely floored now.

<!-- team-merge-note -->
## team-merge adoption (2026-06-16): cost 27435→21376 (+0.250 pts)
Adopted byte-exact net from `submission-from-team/` (local train+test+arc-gen exact; opset 16).
- ops: Andx24, Equalx19, Wherex14, Orx10, ReduceSumx8, LessOrEqualx8, Addx6, Greaterx4, Subx4, GreaterOrEqualx4
- working mem by dtype: bool:10682B, f16:6520B, f32:4080B
- dominant tensor: idx32 [1, 1, 30, 30] f32 (3600B)
- optimization landed on: low-precision bool planes; works on ~1x1 crop, Pad to 30 (output-free); reduced-channel intermediate C=1; Einsum/Conv value-plane collapse; reduction-based feature extraction
