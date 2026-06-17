# task076 — dihedral decoration copying (SOLVED r47 session: 79964 -> 56617, +0.35)

RULE (ref /tmp/ng/solve076.py, 266/266, derived fresh from data —
faster than reading the 1326-node banked model):
Grids 13..15 square. Structures = 8-conn comps of NONZERO cells: a
4-colored shape + attached decoration cells (decorations chain through
each other — comp on nonzero, NOT on 4s, else far decoration cells
detach). LEGEND = the comp with 1/3 decorations; every comp has
exactly ONE 2-anchor. Each bare target comp (4-shape + lone 2) gets
the legend's decorations under the dihedral transform D mapping
legend 4-shape onto target 4-shape AND legend 2-offset onto target
2-offset (windows centered on the 2s make this one test). First D in
fixed order [id, fliplr(x), flipud(y), rot180, transpose, rot90,
rot270, anti-transpose]; paint only empty cells. Mined: max cheb
radius from anchor 5; max flood depth 5; 3-4 anchors (1 legend + <=3
targets); zero stamp collisions on empty cells; 692 windows polluted
by foreign comps (=> flood isolation mandatory).

ONNX (56617 = 1902p + 54715m, opset 14, scratch_task076_legend.py):
- 15x15 frame, einsum extraction (V + Occ), pal+1 Equal, Pad 30.
- ANCHORS VIA TopK: scores = ch2flat * (226-arange); TopK k=4 gives
  lex-ordered anchors + validity (value > 0.5) in one op.
- 11x11 windows: double-Gather from 16x16 zero-padded Vh, sentinel
  index 15 for OOR (grid rows <=14; padded row 15 guaranteed zero).
- OWN-COMP FLOOD on stacked (1,4,11,11): 6x [MaxPool3x3 * nonzero].
  8-conn comp separation => foreign cells at cheb >= 2 and a 3x3
  masked dilation can never leap the gap (5x5 jumps CAN - unsafe).
- Legend select: has-1/3 ReduceMax per channel x validity; Lw = sum-
  select. 8 dihedral flips as static perm-Gathers on flat (121,)
  (tables built with D-INVERSE: out[u] = Lw[Dinv(u)]).
- CONGRUENT-SHAPE MATCH AS DOT: D matches <=> dot(D(L4), T4) == |L4|
  (equal cell counts make subset = equality). One MatMul (8,121)x
  (121,1) per anchor -> 8 dots; first match via ArgMax(match*desc).
- stamp = MatMul(Dsel (1,8), flip matrix (8,121)) = the SELECTED
  dihedral FULL value window; paint-only-empty makes the 4s/2 in it
  harmless (they land exactly on the target's own 4s/2). Placement
  by sentinel double-Gather; stamps Add-combined (collision-free).
Hidden assumptions: grids <= 15x15; radius <= 5; flood depth <= 6;
<= 4 anchors; one legend with one 2; targets congruent to legend.

## r172 WIN — general u8-conversion pass: 56617 -> 44177 (+0.2481, claude-derive). 266/266 exact.
`/tmp/u8_convert.py 76` -> `/tmp/ng/task076_u8.onnx`. WALL task, but pure dtype-only replica
preserving the function on ALL inputs => wall-risk N/A.

The float-locked CORE (8 MatMul correlation, 2 Einsum value grid, ReduceSum, TopK) produces only the
color GRID (t41/t42, colors 0..4) + small correlation scores + i64 position indices (Div/Mod). The
big memory is the COLOR-ASSEMBLY chain (Gather/Pad/Add/Mul/Reshape/Sub/Where/Equal -> the
(1,1,15,15)/(11,11)/(16,16)/(30,30) value planes, ALL values 0..5 per range_probe) + the (1,4,11,11)
MaxPool/mask planes ({0,1}/small). NONE feed a float-only op, so they convert to u8 with boundary
Casts only at the lock outputs. This is the r165 big-net value-chain u8 lever, now AUTOMATED.

The pass (see findings.md "r172 — GENERAL u8-CONVERSION PASS"): float-lock set =
operands+outputs of {MatMul,Einsum,ReduceSum,Div,Mod,TopK,Conv,ConvT}; U8SET = range_probe-u8safe
MINUS locked (127 of 153); retype U8SET value_info -> u8; auto-insert boundary Cast at each
SAME/CMP dtype mismatch; SPLIT dual-role consts via lazy `name_u8` copies (i7=4.0 is used in BOTH a
u8 Equal AND a float Equal(t170,i7) -> global recolor would break the float use); fractional CMP
threshold (i5=0.5 vs a u8 value) -> cast the u8 side UP to f16. 34 boundary casts, 8 u8-copy inits,
pruned 7 now-unused float inits. Floor here = the MatMul/Einsum correlation core (float-only ops).

## r-pending WIN -- fuse redundant bool->u8->f16 Cast chains: 44177->43661 (WALL) [claude-derive]
`work/fuse_cast_chains.py 076`. Dropped pointless interior u8 cast(s) wedged before an f16 cast (ng_c_*/_v_*). bool->u8->f16 == bool->f16 byte-identically => hidden-safe. See findings tick 7.

<!-- team-merge-note -->
## team-merge adoption (2026-06-16): cost 43661→35043 (+0.220 pts)
Adopted byte-exact net from `submission-from-team/` (local train+test+arc-gen exact; opset 14).
- ops: Gatherx20, Castx10, Subx9, Slicex8, MaxPoolx4, Mulx4, ArgMaxx4, Addx4, Orx3, Concatx3
- working mem by dtype: f16:12168B, bool:10402B, f32:8100B, u8:2985B, i32:940B, i64:352B
- dominant tensor: s14 [1, 4, 15, 15] f32 (3600B)
- optimization landed on: low-precision f16 planes; works on ~1x1 crop, Pad to 30 (output-free); reduced-channel intermediate C=4; Einsum/Conv value-plane collapse; reduction-based feature extraction
