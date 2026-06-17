# task051 — arrow + marker ray (SOLVED, 265/265)

cost 22066 (blend) -> 11772 (claude-derive,
scratch_task051_arrowray.py), gain +0.63.

## Rule (derived from data, numpy-verified 265/265)
Variable grids 10..20 x 10..20. Two colors present: a MARKER that
appears exactly ONCE, and an arrow BODY (the other color, count > 1).
Output = input + a ray in the MARKER color, emitted from just beyond
the body's far extent along the marker's own row/col, running to the
grid edge.
- Direction axis = argmax(|body-centroid - marker|) over the two
  axes; sign = sign of that offset (the ray points AWAY from the
  marker, past the body).
- Vertical ray fills column c1 for rows > rmax (if dR>0) or < rmin
  (dR<0); horizontal fills row r1 for cols > cmax / < cmin.
- The ray overwrites only empty cells out to the edge; it never
  reaches back through the body (extents guarantee disjointness).

## Architecture (11772 = 699 params + 11073 B, 20-frame)
- V1-domain einsum (E20). Colors come from RAW channel counts, not
  the plane: counts = ReduceSum(input,[2,3]); marker val = the
  channel with count==1, body val = the channel with count>1.5
  (arCh0 zeros the count-1 / bg channels so the ReduceSum picks one).
- ALL geometry on row/col COUNT VECTORS (40B each), never on 800B
  planes: mrow/mcol/brow/bcol = ReduceSum of the masks; marker pos,
  body centroid sums, and the 4 extents (rmax/rmin/cmax/cmin) are
  1-D reductions of those vectors against iota. rmin via the
  (19 - max(19-iota)) reflection trick.
- KEY TRICK — the whole 4-direction select collapses to ONE outer
  product. Build A (1,1,N,1) = vert?vmask:rowsel and B (1,1,1,N) =
  vert?colsel:hmask, each pre-blended by the vert flag; ray = A*B.
  The cross terms vanish because the unused branch is zeroed, so a
  single Mul paints exactly the chosen-axis half-line. No per-
  direction plane machinery.
- Ray gated in-grid via And(ray>0.5, V1>0.5); one Where(ray, mval,
  Vh); Pad to 30; Equal pal1.

## Footguns hit
- ReduceMax axes are an ATTRIBUTE at opset 14 (axes=[2]/[3]), not an
  input — first build passed axes as a 2nd input and failed
  onnx.checker. ReduceSum keeps axes as an input.
- V1 plane: marker/body colors must come from channel counts, not
  from the plane, because which color is the single marker varies
  per example (every (marker,body) pair appears in the data).

## Hidden-set assumptions
- Exactly two nonzero colors; one appears once (marker), one many
  (arrow body). One ray per grid. Ray color = marker color. Holds on
  all 265 local examples across the full 10..20 size range.

<!-- team-merge-note -->
## team-merge adoption (2026-06-16): cost 11732→11205 (+0.046 pts)
Adopted byte-exact net from `submission-from-team/` (local train+test+arc-gen exact; opset 13).
- ops: Castx11, Subx9, Lessx9, ReduceMaxx8, Absx7, Andx7, Mulx7, Greaterx4, Orx4, Addx3
- working mem by dtype: bool:4114B, f32:3920B, u8:1861B, f16:1212B
- dominant tensor: lab_f [1, 1, 30, 30] f32 (3600B)
- optimization landed on: low-precision bool planes; works on ~1x1 crop, Pad to 30 (output-free); reduced-channel intermediate C=1; Einsum/Conv value-plane collapse; reduction-based feature extraction
