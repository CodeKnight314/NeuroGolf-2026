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

## tick84 padded-plane u8 demote — claude-derive 8885→8210 (+0.079), 267/267 exact, gated+adopted
Pad(t54 f16 (1,1,15,15) [0,10] int)→padded f16 1800B; Equal(padded,[1..10] f16)→out. Cast t54→u8, Pad
u8 (default 0), Equal vs u8 [1..10]. padded 1800→900B (minus 225B u8 cast plane). HW=225>90 so bool-pad
worse; u8-demote is the right lever for f16 padded planes with integer values.

## Pass (claude-derive): 8210 -> 7305 (+0.1168), 267/267
Value-chain u8 demote (tick85 + tick93). The net splits into a VALUE chain (t13 plane ->
t15/t18/t19/t43/t44/t52/t54; colors/positions <=14) through only Greater/Less/Equal/ReduceMax/
Where (all u8-safe; u8 ReduceMax verified) and a MASK chain (t20/t21..t48) that feeds the lone
ReduceSum (no u8 kernel) and stays f16. The chains touch only via bool Equal(t13,t15)->t20/t22,
so demoting the value chain leaves ReduceSum untouched. Cast(t12->u8); thresholds i6 1.5->1,
i7 0->0 (u8); t54 now u8 so t54_u8 cast is identity -> dropped, Pad reads t54. Build:
scratch_task293_valu8.py. This is the canonical "ReduceSum-isolated value chain" demote pattern.
