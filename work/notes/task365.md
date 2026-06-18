# task365 — pick max-2s rectangle (cost 11951, was 26278, +0.79) [claude-derive]

Rule: 10x10 with 2-3 solid pattern rectangles (8/1/2 mixes, bbox gap >= 2);
output = crop of the rect containing the MOST 2s (always unique). 266/266.
GOTCHA: densest-3x3-of-2s seed proxy FAILS (211/266) — counts can be spread;
need the true per-rect total.

Per-rect sums WITHOUT segmentation (works because rects are solid):
- run-boundary reads: lastzero-left = runningmax of Where(occ, -1, ciota)
  via ONE asymmetric-pad MaxPool; nextzero-right = -runningmax of
  Where(occ, -100, -ciota), Min-clipped to G. Run sum = cumP[nextzero] -
  cumP[lastzero+1] where cumP = zero-padded prefix sum (triangular MatMul),
  read with GatherElements (f16 data + int32 index planes both work).
- horizontal run-sum of m2, then vertical run-sum of that = the rect's
  total, constant across the rect (each h-sum = that row's count; the
  v-run spans all rect rows). Zero cells self-zero (nextzero==lastzero+...).
- winner = Equal(total, ReduceMax) & occ -> profile ArgMaxes -> bbox;
  crop = 3-axis Slice of input (1,10,7,7) fixed over-read (max blob 7 rows);
  1x1 chiota Conv value plane; h/w sentinels kill over-read junk (gap>=2
  neighbors land at j>=w); Equal at 7x7 + free bool-Pad. 327 params.

## HANDOFF — integral-image redesign (est 11949 -> ~6K, +0.67)
The run-boundary machinery (~7K of (1,1,10,10) tensors) should be replaced
by ONE einsum integral image + per-rect corner reads:
- P (11,11) = einsum("ih,bchw,jw,c->ij", L, input, L, e2) with L (11,30)
  tril-selector (L[i,h] = 1 if h < i <= 10; 330 params, used TWICE in the
  same equation). P[i,j] = # of 2s above-left of (i,j). rect 2-count =
  P[r1+1,c1+1] - P[r0,c1+1] - P[r1+1,c0] + P[r0,c0] — 4 scalar Gathers
  from flattened P per rect.
- occ (10,10) = einsum("ih,bchw,jw,c->ij", E10, input, E10, nz10) with
  E10 = [I10 | 0] (10,30). tl corners = occ & !up & !left (shifts via
  (10,10) Sh matmuls); enumerate <=3 rects via TopK on flatpos*tl
  (task264 pattern). NOTE: br corners in raster order DO NOT match tl
  order when rects share rows — derive h/w from runs at each tl corner
  (Gather row r0 of occ, first zero right of c0), not by pairing corners.
- finish: V10 value plane (10,10) via chiota einsum, Pad to 17x17 f16
  (pad-before-dynamic-Slice), slice (1,1,7,7), sentinels, Equal + free
  bool-Pad (replaces the 1960B 10-channel crop).

## v2 ADOPTED — integral-image redesign (cost 6366, was 11949, +0.63)
Built per the handoff above; 266/266 exact. scratch_task365_integral.py.
- P (11,11) = einsum("ih,bchw,jw,c->ij", L, input, L, e2), L (11,30)
  tril used TWICE. cnt (3,) = sign-matrix einsum "abc,ac->b" over a
  (2,3,2) stack of 4 corner reads (rows-Gather (6,11) + GatherElements
  (6,2) — no flat-P reshape needed).
- occ (1,1,10,10) in ONE einsum "ih,bchw,jw,c,x->bxij" — a 5th (1,)
  dummy operand emits the extra size-1 axis (no Reshape). 5-operand
  einsum runs fine on ORT CPU.
- tl corners: 2x2 Conv [[0,-1],[-1,1]] pads [1,1,0,0] -> y = occ-up-left;
  corner iff y > 0.5. Slots: TopK(3) on y*(100-flatpos); validity =
  vals > 0.5 (kills junk slots via cnt*valid before ArgMax; junk slot
  cnt can be a real sub-box count — MUST zero it).
- run boundaries per slot (br corners can't be raster-paired with tl):
  nextzero right/down = Min(-MaxPool(Where(occ,-100,-iota)), 10),
  asymmetric pads [0,0,0,9]/[0,0,9,0], gathered per slot via
  Gather(axis=2)+GatherElements(axis=3) on the 4D plane (no 400B flat).
- whole corner/run block in f16: f16 MaxPool + f16 TopK work on CPU ORT
  (probed). Scalar machinery cast back to f32 after the (3,)-gathers to
  dodge the fp16 Min gap.
- finish: V10 einsum value plane -> f16 Pad (16,16) -> dynamic Slice
  (7,7) (r0<=9 -> ends<=16, no clamp) -> h/w GreaterOrEqual NaN
  sentinels -> Equal(chiota f16) (1,10,7,7) -> free bool-Pad output.
  7x7 window is hidden-verified safe (old build passed r18 with it);
  6x6 observed locally but generator allows 7.

## r-tick u8 CROP-TAIL DEMOTE — 6366 → 5863 (+0.0823) [claude-derive] `scratch_task365_u8tail.py`
The crop-value tail held color values 0..10 in f16: t84(f32 einsum, input-locked)→t85=Cast(f16)→
t86=Pad[16,16] (512B, the SINGLE LARGEST tensor)→t87=Slice[7,7]→t90/t91=Where(over-read,sentinel,·)→
t92=Equal(t91,i6 palette). No negatives → u8-safe. Cast t84→u8 directly (skip f16); patch vi for
{t85,t86,t87,t90,t91}→u8 (keep value_info: data-dependent Slice elsewhere); palette i6 f16→u8.
t86 512→256B + three [7,7] planes halve ≈ −503B. 266/266 exact.
GOTCHA (load-bearing): the over-read sentinel i20 was **NaN** in f16 (Equal(NaN,·)=all-false →
all-zero one-hot at over-read cells, DISTINCT from color-0 channel-true). NaN→0 in u8 would falsely
Equal channel0. Fix: sentinel = **255** (a non-color; palette is 0..9) → Equal stays all-false. The
two value-plane Einsums t28≠t84 (t28 collapses color-2→1 for ranking) so NOT shareable. The integral
image t60[11,11] + t28/t84 are all input-coupled Einsums → f32-locked (the remaining floor).
