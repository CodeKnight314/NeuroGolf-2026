# task328 — corner-spiral Voronoi (cost 18525, was 40447, +0.78) [claude-derive]

Rule: 2-4 colored cells sit at the corners of an NxN grid (N in [6,18], all
square). Every cell is owned by the nearest present corner (EUCLIDEAN, strict
— any tie is blank) and painted the owner's color iff chebyshev distance from
the owner is even (concentric square rings). Verified 267/267 numpy + ORT.

Key geometry: all pairwise Voronoi boundaries are LINEAR — with
x = 2r-(N-1), y = 2c-(N-1): vs vertical neighbor x<0, vs horizontal y<0, vs
diagonal x+y<0 (per-corner sign flips). Strict Less = ties blank for free.

Net (opset 14; scratch_task328_cornerspiral.py), corner stack [TL,TR,BL,BR]
on the channel axis, ENTIRE pipeline on an 18x18 canvas (v2; was 30x30):
- N = Sqrt(ReduceSum(input)); corners: 2-axis col0 slice (1,10,18,1) +
  row-sums profile (1,10,30,1); TR/BR by subtraction; values/presence via
  MatMul with [0..9] / [0,1..1].
- ownership: Less(Xs (1,4,18,1), thrX) & Less(Ys, thrY) & Less(Xs, -Ys+thrD);
  absent neighbors fold in as +1000 thresholds. NO r<N/c<N bound Ands:
  outside-grid paint lands at 200+v/300+v after the +100 sentinels — not in
  the palette, so it self-erases (v3 trim).
- ring parity: P0 = [max(r,c) even] 18x18 bool INITIALIZER (324 params);
  TR/BL/BR patterns = Gather(P0, N-1-iota) reflections.
- V = Conv(cast f16(own & P), corner-values+100 (1,4,1,1)) + 100 row/col
  sentinels; Pad(V, value=100) f16 to 30x30 (1800B) then
  Equal(V30, [0,101..109]) = free output. Pad-f16-then-Equal beats
  Equal-at-K-then-bool-Pad whenever 10*K*K > 1800, i.e. K >= 14.

## 2026-06-16 u8 output-frame demote (-> 17949, r218) [claude-derive]
Output frame Cast-before-Pad (generic_u8frame.py): value plane `t108` (integer, range-probed,
<256) -> Cast u8 -> Pad u8 (1800B->900B) -> Equal(u8 palette) -> output. Byte-exact,
function-preserving (hidden-SAFE even if WALL). Value path ['Conv', 'MatMul', 'ReduceSum']-locked
(no u8 kernel) -> FLOORED for further dtype at 17949. The value-path lock does NOT block the
frame; a prior value-path DRY audit (if any) is orthogonal.
