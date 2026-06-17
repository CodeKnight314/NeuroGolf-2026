# task205 — hidden block row/col expansion (SOLVED, 266/266)

cost 68892 (blend-lbcopy, 109 nodes) -> 32127 (claude-derive,
scratch_task205_blockexpand.py), gain +0.76.

## Rule (decoded from banked graph, numpy-verified 266/266)
Full-noise grid (15..30 per side, all 10 colors incl 0) hides one
near-uniform block (majority "block color" + sprinkled minority
cells, one minority color).
1. Anchor: any uniform 3x3 window -> block color (all anchors share
   one color; generator guarantees no uniform 3x3 in noise).
2. Pure rows = rows containing a horizontal 6-run of block color;
   pure cols = cols with a vertical 6-run. r0..r1 / c0..c1 = first..
   last pure row/col; output size = (r1-r0+1) x (c1-c0+1) (6..10).
3. Minority cells = in-bbox cells != block color. out(i,j) = minority
   color if row r0+i OR col c0+j contains a minority cell, else block
   color.

## Architecture (32127 = 167 params + 31960 B)
- V1-domain: Conv(input, arange 1..10) -> out-of-grid = 0. Kills the
  banked H/W ReduceMax in-grid machinery, Equal(V,bc) auto-excludes
  out-of-grid (bc>=1), and out-of-output fill 0 matches no pal1
  channel (dynamic output size for free).
- Anchor: Conv(Vh, ones3x3) == 9*MaxPool3x3(Vh) (exact in f16, sums
  <= 90); bc = ReduceMax(Where(eq, maxp3, 0)) — maxp3 doubles as the
  anchor value plane; 0-valued out-of-grid "anchors" are harmless.
  Replaces banked's eq-slice chain + 2x2-conv + w784 priority ArgMax
  + div/mod + flat Gather (all anchors same color, probe-verified).
- 6-runs: Conv(eqb16, ones 6x1 / 1x6), ReduceMax over the run axis,
  Equal==6 -> (30,) pure flags (no full run maps kept).
- Extents: ArgMax fwd + rev-Gather ArgMax (binarized 0/1 f16 flags).
- Minority: bbox = outer And of GE/LE iota vectors; mino = bbox &
  Not(eqb); mc = ReduceMax(mino16 * Vh); rowmin/colmin = ReduceMax
  per axis.
- Paint: clamped shifted Gathers rowmin[min(r0+i,29)] (Min(Add(ar30,
  r0),29) idx), Or outer, Where(or, mc, bc), crop mask = iota <=
  r1-r0 outer And, Where(crop, val, 0), Equal pal1.

## Hidden-set assumptions (inherited from banked = ground truth)
- Banked anchor tests 8 of 9 cells (skips bottom-right); mine tests
  all 9 — verified equivalent on all 266 (blocks always contain a
  full uniform 3x3).
- No stray 6-runs of BLOCK color outside the block (banked relies on
  this too); other colors' runs are irrelevant.
- bbox (pure-span rect) always fully in-grid (block in-grid).

## r173 WIN — general u8-conversion sweep: 32127 -> 29897 (+gain, claude-derive). 266/266 exact.
`/tmp/u8_convert.py 205` -> dtype-only replica: value/mask/coord planes (range_probe u8-safe, non-neg int <=255) cast to u8, float-only locks (MatMul/Einsum/ReduceSum/Conv/Div/Mod/TopK) kept float, boundary Casts auto-inserted, dual-role consts split. Found by the full u8_convert sweep (scan_dtype heuristic had missed it).
