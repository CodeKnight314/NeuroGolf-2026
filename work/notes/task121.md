# task121 — crop the marked blob (cost 1910, was 6530, +1.23)

Rule: several small blobs; exactly one cell of color 8 (the marker, never at
grid edge); output = 3x3 crop CENTERED on the 8, with the center replaced by
the blob color (the unique non-8 nonzero in the crop). Verified 266/266.

Construction (params 644, memory 1266):
- 8-position via ArgMax on ch8 row/col Convs.
- crop = GridSample(input, computed (1,3,3,2) grid) — pre-normalized iota
  inits make the grid build 2 Adds + 2 Concats + 1 Add.
- blob color = Greater(crop counts * mask(ch0,ch8 zeroed), 0.5) -> one-hot;
- out3 = Where(static center mask, blob1h, crop); Pad -> free output.

## tick61 (claude-derive, 2026-06-17): u8-demote the tail, +0.168 (1349 -> 1140)
The final one-hot t31 = Where(center_mask, blob1h, crop) and the blob one-hot t30 were f32
(1,10,3,3)/(1,10,1,1). They are 0/1-valued and consumed only by the terminal Pad. Demoted:
Cast t26 (GridSample crop, stays f32 360B floored) -> u8 for the Where crop branch; Cast t29
(bool blob match) -> u8 for the blob branch; Where u8 -> t31 u8 (90 vs 360); Pad u8 (const 0) ->
u8 output. Grader thresholds >0 so u8 output identical. t26 itself stays f32 (GridSample output
is input-coupled, can't shrink). 266/266. Net -210 (t31 -270, t30 -30, +t26u8 90).
