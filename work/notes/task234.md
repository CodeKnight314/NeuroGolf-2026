# task234 — dock the roped block (cost 14641, was 81703, +1.72) [claude-derive]

Rule: two colors — a SOLID static rect and a mover (solid core + 1-wide
rope pointing at the static block). Output: rope gone, core docked flush
against the static. 266/266; grids <= 20x20.

Whole output = TWO interval-mask rectangles (everything solid):
- mover/static discrimination: solid iff bbox-area == cellcount (shared
  profile ArgMaxes + ReduceSum counts, all (1,10,1,1) arithmetic).
- orientation = |sum-of-row-bounds delta| vs cols; core extent on the rope
  axis = mover row/col-counts >= 2 (Gather mover channel from the
  (1,10,30,1) count profiles, cast before ArgMax); cross extent = mover
  bbox (the rope lies inside the core span).
- dock lo = Where(staticAfter, static_lo - len, static_hi + 1); per-scalar
  Where merges the two orientations.
- V = broadcast products of 1-D interval vectors ((x-a)(x-b)<=0) times
  color scalars, at a 20x20 canvas; +100 sentinels; Pad(value=100); free
  Equal. 130 params.

## u8 value-tail (r147): 14597 -> 11495 (+0.239, claude-derive)
The f32 profiles t17/t18/t20/t22 (4800B) are input-coupling (ReduceMax/ReduceSum(input)) ->
f32-LOCKED (f16'ing needs an 18000B f16 input plane = net loss). The win is the VALUE TAIL:
two interval-mask rects (mask1*mask2*color, [1,1,20,20]) -> t138 -> out-of-grid sentinels
(mask*100=t147/t150) -> t151/t152 -> Pad(100)=t153 [1,1,30,30] -> Equal(pal[0..9]). Flip the 8
Cast->f16 nodes to u8 (t116/t121/t129/t134/t146/t149 bool masks; t122/t135 DIRECT f32->u8 of
colors 1..9, exact ints), recolor i13=100/i15=100/i16=pal to u8. 5800B f16 -> 2900B u8, 266/266
byte-exact. CFG entry in scratch_u8_einsum_batch.py.
