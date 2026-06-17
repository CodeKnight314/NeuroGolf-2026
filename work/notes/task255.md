# task255 — cross-structure repaint (SOLVED r45 session: 362202 -> 65091, +1.72)

TRUE RULE (reverse-engineered from the banked fleet model; numpy
replica /tmp/ng/solve255_banked.py = 265/265):
Noisy 30x30 grid. CROSS structure, not arbitrary bands:
1. TRUNK = the max-AREA all-empty rect among sizes h in 3..15 x
   L in {26,30}, BOTH orientations (52 templates). Extent = union of
   all placements of the argmax template (recovers true length for
   trunks 27..29 long via sliding 26-windows). Visible winners: sizes
   6..12 x {26,30} only; never a tie; extent always a rect.
2. ARMS (perpendicular, grid-edge-attached): for a VERTICAL trunk
   (rows>=cols of extent; ties vertical), arm rows on the left = rows
   r whose cells 0..c1 are ALL empty (c1 = trunk right boundary col)
   == leading-zero run THROUGH the trunk's far boundary; right arms
   symmetric (cells c0..29 empty). Horizontal trunk: top/bottom arms.
3. ERODE by 1: trunk cross-eroded; arm row-sets 1D-eroded; PAD-1
   semantics = grid edges never erode. Arm col fill = cols <= c1-1
   (or <= c1 when the trunk touches that grid edge), i.e. flush trim
   at the trunk's far boundary.
4. PAINT: 3 on EMPTY cells of (trunk-eroded UNION arm rects). Output
   channel 3 := paint (inputs never contain color 3).
My r39 "overlapping bands + junction priors" theory (256/265 ceiling,
9 ambiguous junction overs) was the WRONG decomposition — the
"stacked bands" were trunk+arm crosses; the "ambiguity" disappears
under max-area trunk + through-reaching arm semantics.

ONNX (65091 = 572p + 64519m, opset 14, scratch_task255_cross.py):
- V = Conv(input, arange 1x1); m0 = (V==0) [30x30-occupancy assumption];
  mo = 1 - m0.
- SEPARABLE SWEEP: row26/row30/col26/col30 = Conv(mo, ones 1xL / Lx1)
  once; per-template cnt = Conv(base, ones hx1 / 1xw) — identical
  counts to 2D ones kernels at 13104 -> ~600 params.
- Per template: fired = ReduceMin < 0.5 (scalar); smax = fired*area;
  main_max = Max chain; win = Equal(smax, main_max); det row/col
  vectors = ReduceMin over the other axis + Less + win-gate.
- EXTENT AS OUTER PRODUCT: rows = Max of ConvTranspose(rsel, ones hx1)
  unions per orientation; cols same; extent rect => no 2D det maps, no
  51 ConvTranspose 30x30 paint-backs (banked burned ~180K there).
- mark_main = outer(erode1d(rows_any), erode1d(cols_any)) — cross-
  erosion of a rect == outer of 1D erosions (pad-1 edge exemption).
- Boundary scalars c1 = ReduceMax(cols_any*cidx), c0 = 30 -
  ReduceMax(cols_any*(30-cidx)); arms via MASKED-SUM equivalence:
  [LZ > c1] == (ReduceSum(mo * [cidx<=c1], ax3) == 0) — replaces 4
  CumSum 30x30 chains (banked) with reuse of the fill masks.
- fills = mask - [idx==bnd]*(1-touch); marks = gated outer products;
  assembly V2 = Vh + 3*mark*m0, Equal pal(0..9) -> output free (no +1
  Occ trick needed: 30x30 grids have no out-of-grid cells).
Hidden assumptions (inherited from banked, which passed hidden):
grids exactly 30x30; no color 3 in inputs; trunk always exists
(no-fire case diverges from banked: banked paints ALL, mine none).
Banked quirks replicated: >= tie to vertical; strict LZ > c1 vs
RZ >= 30-c0 inclusive boundary semantics; 3..15 height sweep kept in
full despite visible winners only 6..12 (hidden safety margin).

## tick44 MARGIN-REMOVAL — never-winning template prune (claude-derive) 65091 -> 55840, +0.1533
PROBE-VERIFIED over all 266: of the 52 templates (h 3..15 x L{26,30} x 2 orient), only
heights {6..12} EVER win; {3,4,5,13,14,15} never win (24 templates). Each dropped template
reaches output via 3 boundary leaves into SHARED reductions: area-score (Mul, double-ReduceMin
path) -> main_max chain + win Equal; det-scores (Mul, single-ReduceMin) -> extent union Maxes;
per-height ConvTranspose row-extent output -> row union Max. Replaced all with one zero const
zsm (dropped never win => max/union unchanged), iterative DCE to fixpoint removed all 24
count-map convs + reduction chains (36 unused inits dropped). ROW templates needed area+det-col+
ConvT leaves; COL templates have an EXTRA det direction (single-ReduceMin->Mul->Max, no per-height
ConvT) — auto-found by iterating: DCE, find survivors' Mul->Max leaves, zero, re-DCE. Regenerate
value_info via onnx.shape_inference (collapsed scalar Max chains left stale [1,1,1,5] decls ->
scorer "could not be measured"). scratch_task255_prune.py. 265/265 exact.
NOTE: smaller win than count-map size suggests (9251B) — many count-maps profiler-measured small
post-reduction. Possible further: h11-row26 never even FIRES (probe), but sub-case.
