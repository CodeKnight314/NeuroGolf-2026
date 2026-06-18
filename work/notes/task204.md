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

<!-- claude-derive tick53 -->
## claude-derive adoption (2026-06-17): cost 19466 → 17160 (+0.1261 pts)
EINSUM-CROP fusion (compute-then-crop variant). Cf = Conv(input, cw[1,10,1,1]=[2,1,0..]) made a
value plane [1,1,30,30] f32 (3600B) -> Cast u8 (900B) -> Slice rows/cols 0:20 -> C [1,1,20,20].
The full 30x30 f32 plane + its u8 cast were pure waste (only the 20x20 crop is used). Fused:
`C = Cast(Einsum('ncHW,kc,hH,wW->nkhw', input, cw[1,10], eye20[20,30], eye20))` -> [1,1,20,20]
directly. Dropped Cf(3600)+Cfu8(900), added Cf_small(1600); +600 params (eye20). 268/268.
The flood-fill body (4 gated [3,3] MaxPool dilation hops, Mul-by-P each) is UNTOUCHED — the 4
hops can't collapse to one big MaxPool (gating by passable-mask between hops is essential).

# task204 — value-plane collapse of one-hot Concat (17160 -> 15573, +0.097, claude-derive)
Output was Concat of 4 separately-Pad-to-30 channels (ch0=ch0out, ch1=W, ch2=Feven, ch7=Fodd) =
4x900B. Probed all 268: the 4 masks are binary + partition cleanly (max per-cell sum==1). tick51
collapse: vplane = ch0out + 2W + 3F + 5Fodd (Feven=F-Fodd, so Feven node drops), Pad ONCE to 30,
Equal vs offset palette [1..10] (1,10,1,1) -> BOOL output. vplane in {0,1,2,3,8} maps to channels
0/1/2/7; 0 -> all-zero (out-of-grid). PRINCIPLED (partition is structural to a valid one-hot) ->
hidden-safe. 268/268. Remaining fat: Cf_small f32 1600B reader floor + ~26 (1,1,20,20) u8 logic planes.

## tick-valfuse (claude-derive, 2026-06-17): 15573 -> 14771 (+0.053). 268/268.
Value-composition tail algebra: vplane = ch0out + 2W + 3F + 5Fodd, ch0out = ch0in - F
  => vplane = ch0in + 2W + 2F + 5Fodd = ch0in + 2*(W+F) + 5*Fodd. Collapsed 7-node tail
(ch0out,vp_a,vp_d,vp_b,vp_e,vp_c,vplane) to 5 (wf=Add(W,F); t2=2*wf; u=ch0in+t2; fo=5*Fodd; vplane=u+fo).
-2 u8 planes (-800B). dropped consts c2_204/c3_204.
GOTCHA: ch0in (=C//2) is NOT P (=1-W). C is {0,1,2} on the 20x20 frame: 0=OUT-OF-GRID (sub-20 grids),
1=frame, 2=in-grid bg. ch0in=0 on out-of-grid (=> all-zero output there), P=1 on out-of-grid. Using P
in the tail colors out-of-grid cells color-0 -> 24/268. The erosion (M0..M3) + parity (lpos/m2/par)
logic is the CC-hard core; left untouched. Remaining cost: Cf_small f32 1600 (einsum, f32-input-locked)
+ ~29 u8 planes @400 + vplane30 900. Further wins need fusing erosion/parity ops (risky, correctness-critical).
