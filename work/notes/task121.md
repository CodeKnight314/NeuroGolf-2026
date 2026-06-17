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
