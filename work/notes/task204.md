# task204 — fill hollow-square interiors by side-parity (47250 -> 22288, +0.75) [claude-derive]

268/268. `scratch_task204_scanfill.py`. Variable grids 10x10..20x20, palette {0,1}.
(Was PARKED as "CC-hard" — the bridging blocker is REAL for a naive 4-ray test but
DISSOLVES under point-in-polygon scanline crossing parity. No CC, no flood.)

## Rule (numpy-verified 268/268)
Input = several hollow SQUARE frames in colour 1 on 0-bg. Output = fill each frame's
interior with 2 if the box side S is EVEN, 7 if ODD; frame stays 1; bg/out-of-grid cleared.

## The crack — SCANLINE CROSSING PARITY (dissolves the CC bridging blocker)
A 0-cell is INTERIOR iff the count of VERTICAL-EDGE frame cells strictly to its left in
that row is ODD (point-in-polygon ray casting). A vertical-edge cell = frame with frame
both ABOVE and BELOW (a left/right side), which EXCLUDES the horizontal top/bottom segments
that would otherwise miscount. Bridging-safe: a gap cell between two boxes sees box-A's
left+right sides = 2 crossings (even) = exterior, correctly. The naive "frame in all 4 ray
directions" test bridges separate rectangles (250/268); this scanline test is 268/268.
- vert = Conv(frame, ones[1,1,3,1], pad[1,0,1,0]) == 3   (frame with frame above & below)
- leftcross = CumSum(vert, axis=W, exclusive=1);  interior = bg AND (leftcross is ODD)

## Parity fill (per-cell, no segmentation)
leftFrameCol & rightFrameCol are CONSTANT across an interior run, so run width
W = rightFrameCol - leftFrameCol - 1 needs no segmentation. Get each with ONE MaxPool
(a [1,20] kernel with asymmetric padding = cumulative max along the row; MaxPool is
f16-safe locally, unlike the missing fp16 elementwise Max/Min):
- lfc = MaxPool(vert*(col+1), [1,W], pad left W-1)        = leftFrameCol0idx + 1
- rfcraw = MaxPool(vert*(W+1-col), [1,W], pad right W-1)  = 21 - rightFrameCol0idx
- Wd = 21 - rfcraw - lfc;  par = Mod(Wd, 2);  fill = 2 + 5*par   (7 odd / 2 even)
Mod(x,2,fmod=1) = parity in ONE op (vs the Floor chain's 4) — opset-14 legal, not banned.

## Construction (22288 = 88p + 22200m, opset 14)
Work at 20x20 (max grid). value plane VP = Sum(99*(1-ingrid), frame, interior*fill)
[out-of-grid 99 / bg 0 / frame 1 / interior 2|7]; Pad 20->30 const 99; Equal(VP, palette
0..9) straight into "output" (free). 2 forced-f32 slices (frame+bg, 3200) + Pad (1800) +
~22 f16 (1,1,20,20) detect/parity planes are the floor.

## Reusable (-> findings.md)
SCANLINE-CROSSING-PARITY interior detection for hollow axis-aligned frames — the bridging-
safe, CC-free, flood-free replacement for "enclosed by frame in 4 directions". Applies to
the whole hollow-rectangle family (task029 separator-frame, task192 solid-rect, task222
unique-rect). + MAXPOOL-AS-CUMULATIVE-MAX (asymmetric-pad [1,N] kernel = running max/min
along an axis, f16-safe) for nearest-feature-along-a-row without a shift-Max chain.

## 2026-06-16 u8 output-frame demote (-> 21789, r218) [claude-derive]
Output frame Cast-before-Pad (generic_u8frame.py): value plane `t40` (integer, range-probed,
<256) -> Cast u8 -> Pad u8 (1800B->900B) -> Equal(u8 palette) -> output. Byte-exact,
function-preserving (hidden-SAFE even if WALL). Value path ['Conv', 'CumSum', 'Mod']-locked
(no u8 kernel) -> FLOORED for further dtype at 21789. The value-path lock does NOT block the
frame; a prior value-path DRY audit (if any) is orthogonal.

<!-- team-merge-note -->
## team-merge adoption (2026-06-16): cost 21789→20166 (+0.077 pts)
Adopted byte-exact net from `submission-from-team/` (local train+test+arc-gen exact; opset 16).
- ops: MaxPoolx8, Mulx8, Subx5, Padx4, Modx2, Convx1, Slicex1, Castx1, Divx1, Addx1
- working mem by dtype: u8:14000B, f32:5200B
- dominant tensor: Cf [1, 1, 30, 30] f32 (3600B)
- optimization landed on: low-precision u8 planes; works on ~20x20 crop, Pad to 30 (output-free); reduced-channel intermediate C=1; Einsum/Conv value-plane collapse
