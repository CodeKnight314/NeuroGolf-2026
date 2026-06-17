# task192 — keep solid 2x2-block regions, recolor to dominant M (51968 -> 16850, +1.13) [claude-derive]

265/265. `scratch_task192_valplane.py`. Variable grids H,W in [10,20] at origin.
(Was PARKED 4-pass/4-dry as "needs connected-component bbox-fill" — but the BANKED net
never did CC; it used a 2x2-block-dilation that the prior lanes overlooked. The whole win
was collapsing the banked net's fat one-hot ASSEMBLY tail, not re-deriving the rule.)

## True function (= banked net exactly, NOT the eyeballed bbox-fill)
- in_grid = ReduceSum(input over channels) = occupancy (1 in-grid / 0 out).
- sq_count = Conv(input, k2_nz) where k2_nz = ones on channels 1-9 (ch0=0), 2x2 kernel =
  # of NON-BG cells in each 2x2 window. `>3.5` = a solid (all-4-nonbg) 2x2 block.
- part = ConvTranspose(sq_good, ones 2x2) dilates block-hits back to covered cells;
  keep = part>0.5 = cells in/under any solid 2x2 block (= the rectangles; isolated noise
  never forms a 2x2 block so it's dropped, holes get covered by overlapping blocks).
- M = ArgMax over per-color counts of channels 1-9, +1 = the single global dominant non-bg
  color. EVERY kept cell is painted M (banked: fg9 = keep * one-hot(M)). Background elsewhere.

## The collapse (value-plane paint tail)
Banked materialized fg9 (1,9,30,30 f16 =16200B) + out_h (1,10,30,30 f16 =18000B) = 34200B
(66% of cost) just to assemble the 10-channel one-hot, then Cast->output. Replaced with a
SINGLE (1,1,30,30) f16 VALUE PLANE via two float Wheres:
  bgval = Where(in_grid_b, 0, 99)        # in-grid-bg -> 0, out-of-grid -> 99 sentinel
  VP    = Where(keep_b, M, bgval)        # kept -> M (1..9)
  output = Equal(VP, palette 0..9)       # (1,10,30,30) bool straight into "output" (free)
Also dropped the `keep` f16 cast — float Where consumes keep_b (bool) directly. -34200+1800.
Detection floor now = the forced-f32 input touches: in_grid (3600) + sq_count Conv (3364) +
in_grid_b/sq_good/part/keep_b f16-bool planes (~4400) + counts/arg (~84). 16850 = 75p + 16775m.

## Reopen lever (untaken, ~+0.15)
Max grid is 20x20. The f16 chain (sq_good 29x29 1682, part 1800, bgval/VP 1800 ea) could run
at ~20x20 if sq_good_b (bool, 29x29) is Sliced to 19x19 before the Cast+ConvTranspose, then
VP Pad'd 20->30 with const 99. The forced-f32 in_grid/sq_count stay 30x30 (slicing the f32
input costs 16000B, never worth it). Adds ~4 Slice/Pad nodes for ~+0.15 — do as a clean
follow-up pass, not worth risking this banked +1.13.

## Reusable (already in findings.md)
VALUE-PLANE PAINT TAIL: when a net assembles a multi-channel one-hot output via Concat/Mul of
broadcast masks (fg = mask * one-hot(color)), collapse it to ONE (1,1,H,W) value plane (kept
cells = color value, bg = 0, out-of-grid = sentinel 99) and Equal vs the 0..9 palette straight
into "output". Use float Where to consume bool masks directly (no f16 cast of the mask).
Saves the full (1,K,H,W) assembly (here 34200B -> 1800B). [also task222 v2, task185]

## FOLLOW-UP: u8 recolor TAIL (16850 -> 15048, +0.113, r165, claude-derive)
`scratch_task192_u8tail.py`. The value-plane tail (bgval=t26, VP=t27, both [1,1,30,30] f16)
holds only small color ints (range_probe: t26/t27 ∈ [0,99]). Flip Cast(ArgMax→t24) to=UINT8;
retype t24/t25/t26/t27 → u8; retype consts i2/i11/i12/i13 → u8. The out-of-grid sentinel is
**already 99** (non-neg — NO flip; Equal(99,pal 0..9)=all-false=o.o.g all-zero, byte-exact).
u8 Add needs opset≥14 (net is 14 ✓). Drops t26+t27 (1800→900 each) = −1800B. 265/265 exact.
The forced-f32 in_grid (t14) + sq_count Conv (t16) stay f32 (input-coupling). The "reopen
~+0.15" crop idea above is SEPARATE (and overfit-ish) — untaken. Hidden-safe: dtype-only
replica, function-identical on all inputs.

LESSON: a net mis-tagged as a different lever (here CROP) can hide a clean unmined dtype tail.
The crop "29" was a Conv output dim, not a box; the win was u8 on the recolor tail.

## WIN: u8-MaxPool dilation + Mul-fold tail + H/W-rectangle in_grid (15048 -> 9169, +0.4954, claude-derive). 265/265 byte-identical.
`scratch_task192_maxpool.py`. The two f32 INPUT-READERS (in_grid occupancy ReduceSum=3600,
sq_count Conv=3364) are the genuine floor (var grid, no static slice -> NOT crop-frontable;
this is what "input-reader-f32 wall" meant for 192). But ALL the morphology around them was
rewritten function-identically for ~5900B:
- **(A) keep dilation: f16 ConvTranspose -> u8 MaxPool.** keep = OR-dilation of the solid-2x2
  mask. Old: Cast(sq_good->f16) -> ConvTranspose(ones2x2) -> Greater>0.5 (t18 1682 + t19 1800
  f16 + t20 900 bool). New: Cast(sq_good->u8) -> `MaxPool(kernel2x2, strides1, pads=[1,1,1,1])`.
  max over the 2x2 window of a {0,1} mask == OR-dilation == ConvTranspose>0.5 (threshold &
  max commute). MaxPool's **`pads` attr absorbs the 29->30 grow** so NO explicit Pad plane.
  u8 MaxPool pad value (0 / -inf, irrelevant since data >=0) is byte-safe. -> t18u(841)+keep_u8
  (900) u8. Saves t18+t19+t20 (4382) for 1741. KEY: a ConvTranspose/Conv used purely as a
  bool max-dilation is an f16 plane pair that collapses to ONE u8 MaxPool with a pads attr.
- **(B) recolor tail Mul-fold.** Old: bgval=Where(in_grid,0,99) [t26 900]; VP=Where(keep_bool,
  M,bgval) [t27 900] -> needs keep as BOOL. New: km=Mul(keep_u8,M) [keep->M, else 0, uses
  keep_u8 directly so NO keep_bool]; VP=Where(in_grid,km,99). All keep cells are in-grid (a
  solid 2x2 block is all non-bg hence in-grid), so Where(in_grid,...) is exact. 2 planes, drops
  the bgval plane AND the keep-bool cast.
- **(C) in_grid from H/W rectangle (kills the 3600B f32 occupancy plane).** t14 (ReduceSum over
  channels = occupancy, [1,1,30,30] f32) existed ONLY to make in_grid bool. The in-grid region
  is ALWAYS the solid origin rectangle [0,H)x[0,W) (ARC grids are rectangular at origin, even
  all-bg rows count via ch0). Rebuild: row_has=ReduceMax(input,axes=[1,3])[1,1,30,1] (120B),
  col_has=ReduceMax(input,axes=[1,2])[1,1,1,30] (120B); H=ReduceSum(row_has,[2]), W=ReduceSum
  (col_has,[3]); in_grid=And(Less(iota_row,H), Less(iota_col,W)). occupancy>0.5 of a solid
  rectangle == the H/W rectangle byte-identical (no holes possible: bg has ch0=1). Trades a
  3600B full plane for two 120B strips + scalars. **This is the escape from the "input-reader
  f32 wall" for a FULL [30,30] occupancy/mask plane: if it's only thresholded to a rectangle
  mask, derive the rectangle from 1-D row/col presence strips instead of materializing 30x30.**
DISPROVES the "reopen ~+0.15 crop" idea above (crop the f16 chain to 20x20) AND the input-reader
wall framing: the win was 3x bigger (+0.50) via dtype+fold+strip-rebuild, NOT cropping. The f32
input-readers stay; everything else shrank. Hidden-safe: function-identical on all inputs
(rectangular-grid + solid-2x2 invariants hold on hidden too).
