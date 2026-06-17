# task064 — connect dots to rectangle (cost 21368, was 89767, +1.44)

Rule: one solid rectangle (color A), isolated-ish dots (color B; pairs occur).
Every dot whose row lies in the rect's row span gets a horizontal segment of
dot color from the rect edge to the dot; same for columns. Cells strictly
between two dots on the same side also fill (union of segments). 219 lines in
arc-gen have dot pairs with no rect — fills MUST be gated on the rect span.

Color identification (count-min fails: arc-gen 42 ties rect 3x3=9 vs 9 dots):
- rect channel = present & (bbox area == count) & (h>=2) & (w>=2). Dots never
  form solid 2D blocks (verified all 267); bg always has holes so never
  qualifies; a hypothetical 1xN dot line is killed by h,w>=2.
- bg = max count; dot = present & ~rect & ~bg.

Construction (params 68, memory 21300):
- rowcnt/colcnt = ReduceSum on free input (1,10,30,1)/(1,10,1,30); counts.
- per-channel bbox: Min(rowcnt,1) then ArgMax axis=2 keepdims + select_last_index
  (first/last lit row per channel in one (1,10,1,1) i64 each); same for cols.
  int64 Sub/Add/Mul for h,w,area; Equal(Cast(area), counts).
- A plane = Conv(input, W=Cast(Not(bg1h))) — computed 1x1 weights, (1,1,30,30).
- per-line spans: ArgMax(A, axis, keepdims, select_last) -> first/last lit;
  span = GE(iota, first) & LE(iota, last). All-zero line -> ArgMax 0, gated off.
- gates: rect bbox scalars = ReduceSum(Mul(Cast(fR), rect1h)) etc, then
  GE/LE against iota (1,1,30,1)/(1,1,1,30) — scalar compares stay tiny.
- fill = (spanH & gateRow | spanV & gateCol) & Equal(A, 0).
- output = Where(fill, dot1h_f, input) — F32 one-hot written straight to
  "output", free. No palette tail needed.

Verified: numpy rule 267/267, ORT 267/267, scorer ready.
