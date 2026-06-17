# task070 — fill color-8 bounding-box interior with color-3 (fixed 17×17)

cost 7219 → **3461** (r197, +0.735, claude-derive). 266/266 byte-exact.

## Rule (numpy-verified 266/266, fixed 17×17 grid)
Find the bounding box of color-8 cells; fill every EMPTY interior cell (where channel-8 < 0.5) with
color 3. `output = Where(fill, color3, input)`. Interior detected via 4 cumulative-max MaxPools
(occupied-above ∧ occupied-below ∧ occupied-left ∧ occupied-right).

## Win: CROP-RIGHTSIZE-FRONT (the new r197 vein)
The old net (opset 10, 19 params, NO static value_info) computed ch8/inside/ch8_lt/fill all at full
**30×30** → its 7219 cost was entirely **profiler-observed full-frame planes**. Grid is fixed 17×17,
and the logic is grid-local, so redo everything at 17×17:
- `ch8 = Slice(input,[0,8,0,0],[1,9,17,17])` → [1,1,17,17] f32 (1156B not 3600B).
- MaxPool kernels **17** (was 30): cumulative-max-over-axis is identical since all occupied cells are
  within rows/cols 0..16; the dropped rows 17..29 are empty and contribute nothing.
- `fill` [1,1,17,17] bool → **Pad to [1,1,30,30]** (cval=False; bool Pad is ORT-legal in gate-mode) →
  `Where(fill30, color3, input)` → output. Outside the box fill=0 so output=input — byte-identical.
Static value_info now declared at 17×17 → cost = static (3461). Byte-identical function → hidden-safe.

## Generalization (see findings r197)
Signature: FIXED small grid (N<30) + grid-local logic computed at 30×30. The expensive planes need NOT
feed a Slice (070's were downstream bool planes) — they just need the net to operate full-frame. Crop
the input read to N×N, run the logic at N×N, Pad the final mask/plane back to 30×30 before the output op.
