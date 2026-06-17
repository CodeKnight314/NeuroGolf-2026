# task023 — triomino/square exact cover (SOLVED, 266/266)

cost 60139 (banked 298-node CA) -> 28903 (claude-derive,
scratch_task023_triomino.py), gain +0.73.

## Rule (decoded from banked graph + data, numpy-verified 266/266)
Grids 8-9 x 9-11, colors {0,5}. The 5-shape admits a UNIQUE exact
cover by three piece types: 2x2 square, 1x3 horizontal triomino, 3x1
vertical triomino. Output recolors square cells -> 8, triomino cells
-> 2. Cover found by unit propagation: candidates = all-5 windows;
repeat { cells covered by exactly 1 live candidate force that piece;
assigned pieces' cells become covered; prune candidates overlapping
coverage }. Max 5 rounds over all 266 (banked runs 6: 6 Less unit
tests; build uses 6 for hidden margin).

## Architecture (28903 = 76 params + 28827 B, 9x11 frame)
- All three piece types as CHANNELS of one (3,1,3,3) f16 kernel
  (sq at [:2,:2], h at [0,:3], v at [:3,0], anchor = top-left,
  pads [0,0,2,2]).
- Candidates: ONE Conv(five16, W3, bias=[-3.5,-2.5,-2.5]) + Greater(0)
  (per-channel threshold via conv bias).
- Coverage counts: ONE ConvTranspose(live, W3, pads [0,0,2,2]) —
  (C_in=3, C_out=1) weight sums the channels during scatter.
- Round (all f16 arithmetic, no bools/Clips inside):
  cnt = ConvT(live); unit = Cast(Equal(cnt,1)) — no need to mask by
  five/uncovered (pruned cands give cnt 0 there); touch = Conv(unit,
  W3); asg = Min(live, touch)   [Min vs raw counts replaces
  Clip+Mul]; totasg = Max-accumulate; ncov = ConvT(asg) raw; over =
  Conv(ncov, W3) raw; live = Sub(live, Min(live, over))  [prune by
  subtraction, no Clip/Not].
- Output: squares-only coverage = ConvT(Slice ch0 of totasg, 2x2
  ones); V1-domain val = (ch0+five) + 2*five + 6*sqcov -> empty 1,
  triomino 3, square 9; Pad to 30x30 (fill 0 = out-of-grid);
  Equal(pal 1..10) = output.

## Hidden-set assumptions
- Unique exact cover, unit-prop converges <= 6 rounds (banked also
  runs 6 and is hidden-exact; visible max 5).
- Exact cover => assigned squares never overlap (sqcov stays 0/1,
  no clip needed); all counts small => f16 exact.
- 5-content always within rows 0-8, cols 0-10 (grid sizes cap it).

## 2026-06-16 u8 output-frame demote (-> 28102, r218) [claude-derive]
Output frame Cast-before-Pad (generic_u8frame.py): value plane `t82` (integer, range-probed,
<256) -> Cast u8 -> Pad u8 (1800B->900B) -> Equal(u8 palette) -> output. Byte-exact,
function-preserving (hidden-SAFE even if WALL). Value path ['Conv', 'ConvTranspose', 'Max', 'Min']-locked
(no u8 kernel) -> FLOORED for further dtype at 28102. The value-path lock does NOT block the
frame; a prior value-path DRY audit (if any) is orthogonal.
