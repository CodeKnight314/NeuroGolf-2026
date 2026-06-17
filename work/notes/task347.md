# task 347 — derive log (2026-06-11)

## Rule (verified 269/269)
3x6 input: left 3x3 marks in color 4, right 3x3 marks in color 3.
output[r,c] = 6 if either half marked at (r,c), else 0.

## What was there before (647, blend-wguesdon, 18.53 pts)
Slice halves, Cast to bool, Or, Conv recolor, Pad.

## New net (231, 19.56 pts, +1.03) — 5 nodes, opset 14
Beats peer floor 277. 33 params, 198 B:
1. xl = Slice ch4 left 3x3; xr = Slice ch3 right 3x3 (one-hot planes are
   already binary — no Cast/Greater needed). Shared axes init.
2. m = Max(xl, xr) = OR.
3. eq = Equal(m, palette [0,99,...,1@ch6,...]) -> (1,10,3,3) bool; Pad.
   KEY: palx[0] = 0 is legal here because the Equal tensor covers EXACTLY
   the output grid — the "palette must start >=1" rule only applies when the
   compared tensor extends beyond the grid (the Pad adds the outside as
   False for free).

## Generalizable trick
Boolean half-grid combinators (AND/OR/XOR/NOR of panels) = Slice the mark
channels directly (binary already) + one Max/Mul/Sub + palette-Equal with
ch0<-0. XOR = Sub+Abs or Add+Equal(.,1). Nothing else needed: no Cast, no
Conv recolor, no Where. When the value tensor is grid-exact, 0 -> ch0 via
palette is free.

Build: scratch_task347_or.py (repo root).
