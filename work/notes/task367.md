# task367 — sealed-pocket fill (SOLVED r41: 141356 -> 65176, +0.77)
{0,5} pipe networks; fill 0->4. RULE (266/266): fill zero-comps that are
RECTANGULAR, dims <= 5, FULLY SEALED by pipe (ring incl corners; grid
border may replace at most ONE side), with:
- interior rects: always fill
- top/bottom-border and corner (2-side) rects: never fill
- left/right-border rects: fill UNLESS a wall extends COLINEARLY past
  either inner ring corner (4 ext positions: for a left pocket
  rows u..d cols 0..b: (u-2,b+1),(d+2,b+1),(u-1,b+2),(d+1,b+2)).
  That kills "accidental" pockets whose walls are borrowed from
  neighboring structures; clipped rings have exact-C walls.
The r38 audit's "203 vs 65 same-geometry mystery" was partly a numpy
bool-add bug (border-side COUNT computed as OR -> corner pockets
polluted the 1-border class); the real residual discriminator is the
corner-extension test. Filled border pockets occur ONLY on L/R sides
(0/620+ on T/B - real generator asymmetry, rings slide off horizontally).

ONNX (65176 = 976p + 64200m, opset 14, 20x20 crop gamble; grids 10..20):
VIOLATION SEEDS + BOUNDED MASKED SPREAD — no components, no per-size
channels (naive sealed-rect detection would be 75+ conv channels):
- notch vio: z & z@diag & (P@orth1 | P@orth2), 4 diagonals. Kills
  non-rect comps (L-notches), unsealed corners, X-kissing pocket pairs;
  never fires inside true sealed rects (ring corners are pipe).
- run>=6 vio: ONE Conv on the z plane, kernels (2,1,6,6) = 1x6 row +
  6x1 col ones, Equal 6 (fires at window starts; spread covers the run).
- T/B grid-edge zero seeds: z&row0, z&~occ-below (kills T/B + corner
  pockets; L&R-both impossible at width >= 10).
- ext vio: bordL/bordR reach planes (prefix spread 4 iters from col0 /
  ~occ-right); corner-cell gates: TR corner (z & P-above & P-right) of
  a left pocket bad iff P@(-2,+1)|P@(-1,+2); 4 variants x 2 sides.
- spread: 5x [MaxPool3x3 f16 * z] chebyshev masked dilation (5x5 box
  cheb diameter 4; diagonal cross-comp leak safe: sealed rings have
  pipe corners). fill = z & ~vio.
- finish: V = occ + 4*fill + 5*P (f16), Pad 30, Equal pal+1, output free.
Hidden assumptions: grids <= 20x20, colors {0,5}->{0,4,5}, pocket dims
<= 5, L/R-only border fills. Scratch: scratch_task367_pocketfill.py.

## r173 WIN — general u8-conversion sweep: 65176 -> 57476 (+gain, claude-derive). 266/266 exact.
`/tmp/u8_convert.py 367` -> dtype-only replica: value/mask/coord planes (range_probe u8-safe, non-neg int <=255) cast to u8, float-only locks (MatMul/Einsum/ReduceSum/Conv/Div/Mod/TopK) kept float, boundary Casts auto-inserted, dual-role consts split. Found by the full u8_convert sweep (scan_dtype heuristic had missed it).
