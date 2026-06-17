# CROP-CANDIDATE VEIN (discovered r82-session 06-13, after task281 +1.71)

**THE INSIGHT:** task281 (a 6-pass "complex" majority-ring-fill, cost 26276) was actually a
+1.71 freebie — every prior agent built it at 30x30 but ALL grids are <=13. A 30x30 net on a
small grid is a guaranteed big crop win REGARDLESS of rule complexity, because cropping is a
constant-factor (30^2 -> N^2) cut on EVERY plane. My earlier "complex-rule = low headroom"
parking was WRONG: it compared fit-at-30 vs principled-at-30; it never considered the crop.

**METHOD per task:** (1) confirm max(H,W) over train+test+arc-gen (in & out) is small (the hard
size cap). (2) verify the rule in numpy 266/266. (3) rebuild at N=maxHW using Einsum-crop +
single-axis occupancy + nested-Where paint (see findings.md "SINGLE-AXIS EINSUM-CROP"). (4) gate
+ adopt + record + bank.

**EXCLUDE:** WALL tasks (overfit traps — separate handling) and locally-unevaluable
{74,96,115,117,146,286,287,325}.

## Fresh candidates (NOT wall, NOT already-cropped) — cost / maxHW / status
Ranked roughly by EV (cost over the ~5K@N=16 / ~3K@N=10 cropped floor):
- task222  40491  maxHW=16  opset10  UNTOUCHED — biggest fresh, build first
- task004  41710  maxHW=16  opset10  ("hard remainder" — verify rule, may be genuinely hard)
- task128  28853  maxHW=15  opset10  UNTOUCHED
- task279  26330  maxHW=16  CONFIRMED uncropped (enclosure-flood — plane-heavy but crop still wins)
- task245  26588  maxHW=10  opset10  (parked local-rotation — recheck, crop floor ~3K)
- task228  25086  maxHW=10  opset11  (parked eject-corner)
- task037  24010  maxHW=10  opset10  (parked diagonal-connect; my "+0.24" was at-30, crop ~+1)
- task008  23288  maxHW=16  opset13
- task069  20190  maxHW=10  opset14
- task019  19846  maxHW=12  CONFIRMED uncropped
- task011  19405  maxHW=11  opset10  (parked per-block-majority)
- task031  18616  maxHW=12  CONFIRMED uncropped
- task330  17737  maxHW=10  CONFIRMED uncropped
- task354  17007  maxHW=10  opset17
- task093  15458  maxHW=14
- task300  14751  maxHW=15  opset10
- task178  13656  maxHW=14
- task125  13416  maxHW=15  (parked enclosure-outline)
- task089  12622  maxHW=13  CONFIRMED uncropped
- task012  12631  maxHW=12  opset13
- task068  12589  maxHW=10  opset10
- task109  12299  maxHW=13  opset10
- task260  12273  maxHW=10
- task217  12085  maxHW= 9  opset10
- (also re-examine parked: 270 maxHW15, 374 maxHW10, 119 maxHW12, 196 maxHW15, 143 maxHW10,
  354, 361-WALL, 363-WALL)

## DONE this vein
- task281  26276 -> 4757  (+1.71)  [claude-derive, r-pending]

- task222  40491 -> 11682  (+1.24)  [claude-derive, r-pending]  DONE (value-plane solid-rect detect)
- task217  12085 -> 2122   (+1.74)  [claude-derive, r84-pending]  DONE (fractal Kron via Einsum)
- task019  19846 -> 6050   (+1.19)  [claude-derive, r84-pending]  DONE (re-crop tile+dilate to N=12)
- task093  15458 -> 12985  (+0.18)  [claude-derive, r85-pending]  DONE (band grow-by-count; MARGINAL — plane-heavy rule)

## LESSON refining the vein (after 6 builds)
Crop gain is BIG only when the RULE is simple (cropped net is small): 281/128/217/222/019 were
+1.2..+1.74. When the rule is plane-heavy (multi-branch / multi-orientation / many masks), even
cropped it stays fat -> small gain (093 +0.18). So among remaining candidates, prefer SIMPLE-rule
ones (geometric move/fill/fractal/projection). Likely-complex (lower EV): 354 shape-recolor-by-
marker-column, 109 quad-reflect, 069 key-stamp, 330 shape-classify-recolor, 012 motif-expand,
300 shape-extract (variable out). Worth a look next session (simple-ish): 178 (dedup rows/cols),
260 (diagonal echo), 068 (framed-block extract), 089/069 stamping, and the parked-complex set
(245/228/037/011/279/125/374) — crop helps but build is heavier.

## DONE r87-session (06-13, shift-matrix translate vein)
- task008  23288 -> 11171 (+0.73)  slide color-2 onto anchor (bbox contact)        [r86 BANKED]
- task245  26588 ->  5484 (+1.58)  center color-2 in color-3 anchor bbox           [r86 BANKED]
- task031  18616 ->  5974 (+1.14)  crop nonzero bbox to top-left (dr=-rmin)         [r86 BANKED]
- task037  24010 -> 14407 (+0.51)  connect each color's 2 dots w/ diagonal (per-ch) [r87-pending]
NEW VEIN: the shift-matrix translate primitive (findings.md) = any rigid-move/crop task on a small
grid. Checked-and-SKIPPED this session (complex/variable/dry, not worth building):
228 (4-cell 180 eject — box color+structure vary, 26/266 on naive rule), 069 (template-stamp, my
own claude-derive already dry), 143 (min-area CC), 270 (pattern-match plus-stamp), 119 (billiard),
178 (park, ~+0.2), 187 (flood, structural-fat skip), 004 (per-shape symmetrize, learned-conv).
PARKED w/ structure known: task011 (3x3 blocks, sep=5; 4 blocks filled w/ distinct {2,3,4,6} by a
relational/positional key — needs derivation; 19405, maxHW11, +1 if cracked).
