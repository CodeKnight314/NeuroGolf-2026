# task397 — distinct-color drip v2 (cost 7057, was 12405, +0.56) [claude-derive]

Rule (266/266): each 2x2 nonzero block drips a 2-wide column of 3s
below it for D rows, D = #distinct colors in the block (1..4; uniform
blocks drip 1). Grid always 10x10; no column sharing, no overlaps.

Build (scratch_task397_drip.py, opset 14, ~30 nodes):
- DISTINCT COUNT WITHOUT PER-CHANNEL CONVS: P = #equal pairs among the
  4 window cells (6 Equals of VP vs its right/down/diag shifts — shifts
  are einsums against ONE (10,10) shift const used 1x/1x/2x). Partition
  algebra maps P {0,1,2,3,6} -> D {4,3,2,2,1}: 7-entry LUT Gather with
  Cast-i32 plane indices. (D is NOT linear in pairwise equalities —
  {a,a,a,b} has P=3 — the LUT handles it.)
- corners = ones-2x2 Conv == 4 on the occupancy einsum plane.
- per-column scalars: rtop = einsum("bxrc,r->c", corners, iota);
  Dcol = einsum of D*corner; both spread to the second block column by
  adding their own shift-einsum (no col sharing -> plain Add).
- drip mask = GE(i, rtop+2) AND LE(i, rtop+1+D) broadcast (10,1)x(10,)
  — empty columns give [2,1] = never, no existence gate needed.
- finish: reshape + bool-Pad + free Where(m, onehot3, input).
