# task350 — connect aligned 1s with 8s (cost 14762, was 19830, +0.30) [claude-derive]

Rule: scattered 1s; every row/col-aligned pair connected with 8s (exclusive).
267/267. Grids up to 26x24 (rectangular canvas R=26, C=24).

between-test by PREFIX COUNTS, not running-max MaxPool pairs (saves ~1.3K
per orientation at this size): cell between row 1s iff
1 <= rowprefix(c) < rowtotal; prefix = triangular f16 MatMul (676/576
params), total = 1-D ReduceSum. Union of orientations & ~m1; bool-Pad;
free Where(mask, 8-onehot, input). The ch1 slice+cast (3.7K) dominates.

## lessfold (14762 -> 14138, +0.0432) [claude-derive 2026-06-16]
Folded Greater(t9,i3)+Not(t10) -> single Less(t9,i3): t9 in {0,1} so
Not(t9>0.5) == (t9<0.5) byte-exact. Dropped bool plane t10 (624B). 267/267.

**NEAR-FLOORED — don't re-poke for dtype/structure.** memprof breakdown:
- t8 f32 [1,1,26,24]=2496B is the IRREDUCIBLE f32-slice tax. Slice of f32
  `input` is f32; casting full input->f16 first = 18000B (far worse);
  all-f32 compute path = 7688B > 6340B f16 path. So f32 t8 stays.
- prefix-count algo is clean; 9 bool 26x24 planes are minimal for
  range-test (GE+Less+And) x2 orientations + Or + exclusion(Less).
- between-test folds (Mul+GE instead of GE+Less+And) are BREAK-EVEN
  (one f16 plane 1248B == two bool planes 624B). No win there.
- crop already at TRUE max 26x24 (arc-gen sets it; train/test smaller).
Only sub-0.05 scraps remain. Next real win would need a fundamentally
cheaper "connect aligned pairs" primitive.
