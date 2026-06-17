# task293 — crossing-bar over/under swap (SOLVED, 267/267)

cost 23931 (nemotron) -> 8930 (claude-derive,
scratch_task293_barcross.py), gain +0.99.

## Rule (derived from data, numpy-verified 267/267)
Grids 5x5..15x15. A horizontal bar (color A, spans full width) and a
vertical bar (color B, spans full height) cross. In the input one
bar is drawn "over" (continuous through the crossing rectangle); the
output fills the crossing with the OTHER (under) bar's color — i.e.
swaps which bar looks continuous. All non-crossing cells unchanged.

## Architecture (8930 = 516 params + 8414 B, 15-frame)
- V1 einsum (E15). The two bar values = ReduceMax(V) and the 2nd-max
  bar value (ReduceMax of V masked to bar & < Vmax) — no per-channel
  crop needed (that would cost a 9000B (1,10,15,15) tensor).
- HORIZONTAL = the bar with the wider COLUMN span (span-based, NOT a
  per-row count: a 2-wide vertical bar in a 5-wide grid has count 2
  >= W-3, which fooled a count threshold — 259/267. colspan = maxcol
  - mincol via iota fixes it -> 267/267).
- crossing = Hrows (ReduceMax Hplane over cols) x Vcols (ReduceMax
  Vplane over rows). under color = the bar NOT present at the
  crossing in the input: hAtCross = ReduceSum(Hplane*crossing)>0 ->
  if H is over, under = Vcolor, else under = Hcolor.
- VO = Where(crossing, underV, V); Pad 30; Equal palette.

## Footguns
- Classify H vs V by full-dimension SPAN (maxcol-mincol), never by a
  cell-count threshold — narrow bars in small grids break counts.
- Got the 2nd color via ReduceMax(masked) not ReduceMin (local fp16
  ReduceMin support uncertain; ReduceMax is safe).
- Under-bar's rowspan is unchanged by being broken in the MIDDLE
  (min/max rows still reach the edges), so span classification is
  robust to over/under.

## Hidden-set assumptions
- Exactly two nonzero colors, one full-width horizontal bar + one
  full-height vertical bar, crossing once. Output = crossing recolored
  to the under bar. Holds on all 267 local examples (5x5..15x15).
