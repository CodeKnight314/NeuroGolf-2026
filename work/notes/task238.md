# task238 — frame paste, nearest-side recolor (cost 6264, was 64352, +2.33) [claude-derive]

Rule: an 8-shape (square bbox k in {3,4,5}) + a 4-color frame (top/bottom =
horizontal 1-row segments, left/right = vertical 1-col). Output (k+2)x(k+2):
frame ring (corners 0), shape pasted at offset (1,1); each 8 takes the color
of its UNIQUE nearest frame side (row/col distance to the ring), ties stay 8.
266/266. GOTCHA: "adjacent to one side" is wrong (188/266) — it's full
nearest-side Voronoi with ties->8. Also numpy 2.x: bool+bool is OR, not
int sum — cast int() when counting conditions.

Net (scratch_task238_framepaste.py, 7x7 canvas):
- nearest-side plane C via the 1-D min decomposition: rm = min(ii, M-1-ii)
  (1,1,7,1), cm (1,1,1,7); C = Where(rm<cm, rowcand, Where(cm<rm, colcand,
  8)) with rowcand = Where(i<(M-1)/2, tc, Where(>, bc, 8)) all 1-D.
- the RING obeys the same formula (rm==0 edge rows/cols) -> no separate
  ring painter: V = Where(ring, C, S7*C), corners (rm==0 & cm==0) -> 0.
- side colors: r0/r1/c0/c1 = ArgMax/select_last on (1,10,30,1) profiles;
  horiz=(r0==r1)&present&!ch0!ch8, vert=(c0==c1); top = argmin r0 among
  horiz with +1000 absent penalty (Equal vs ReduceMin, chiota dot), etc.
- shape: dynamic 3-axis Slice [8, r0_8, c0_8] FIXED 5x5 over-read (reads
  only ch8 so over-read is junk-free), static Pad to offset (1,1).
- sentinels ii>=M; Equal palette at 7x7 (490B) + free bool-Pad. 80 params.
