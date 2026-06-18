# task109 — figure/background flood (flood family) — occupancy-fusion golf

cost 12299 -> 11352 (+0.080, claude-derive, tick 24). 266/266 byte-exact.

## What was golfed (occfuse lever — see findings.md)
`inpc = Slice(input)->(1,10,6,6) f32` (1440B, top-left 6x6 crop, ALL 10 channels) was the
input-coupling floor. It fed exactly two consumers, BOTH reconstructible from `input`:
  - `occc = ReduceMax(inpc, axis=1, keepdims=1)` [1,1,6,6] = occupancy (max over one-hot channels)
  - `ch0c = Slice(inpc, channel 0)` [1,1,6,6] = background plane
For one-hot input, max-over-channels == sum-over-channels, so both fuse to tiny Einsums that never
build the 1440B plane:
  - occ = Einsum('nchw,Hh,Ww->nHW', input, eyeH, eyeW)  -> Reshape (1,1,6,6)
  - ch0 = Einsum('nchw,c,Hh,Ww->nHW', input, e0vec, eyeH, eyeW) -> Reshape (1,1,6,6)
Net: -1440B (inpc removed) + ~190 params (eye[6,30] shared + e0[10] + shape const). opset 10->12
(Einsum needs >=12) with legacy attr-form Pad -> input-form (borrowed from valueplane2).
scratch_task109_occfuse.py, gated+persisted.

## FLOORED below this
The downstream figc_f = Sub(occ, ch0) and the fill logic are already minimal; the only fat tensor
was the input slice. occ/ch0 are 144B each (can't shrink). No further lever.

## tick36 (claude-derive): 11346 -> 7600 (+0.40) — TWO head/tail folds
Note above said "FLOORED, no further lever" — WRONG. Two structural folds found:
1. ROWFIG HEAD COLLAPSE (+0.136): the fold-row k came from a full `colsum [1,10,30,1]`
   f32 (1200B) -> ReduceSum -> Slice(ch0) -> Sub chain (4 tensors, 1560B) feeding ONE
   ArgMax. rowfig[r] = #non-bg cells in row r = sum over channels 1..9 & w. Collapsed to
   ONE channel-masked Einsum: `rowfig = Einsum('nchw,c->nh', input, [0,1,1,...,1])` ->
   [1,30] f32 (120B), then ArgMax axis=1 keepdims=0 -> k[1]. (`scratch_task109_rowfig.py`)
2. MATMUL+RESHAPE FOLD (+0.264): output corner was `mm=MatMul(W[10,2],base[2,144])`
   [10,144] f16 2880B THEN `corner=Reshape(mm,[1,10,12,12])` 2880B — two 2880B planes,
   identical data. Folded to ONE batched Einsum writing corner directly:
   `base4=Reshape(base,[1,2,12,12])` (576B); `corner=Einsum('oc,ncHW->noHW',W,base4)`.
   Drops the 2880B mm plane. (`scratch_task109_einsum.py`) GENERAL LEVER: any
   MatMul-then-Reshape-to-4D output should fold to a batched Einsum to avoid materializing
   both the 2D matmul result and its 4D reshape.

## tick68 (claude-derive): 7600 -> 6486 (+0.158) — VALUE-PLANE TAIL replaces 10-ch one-hot Einsum
The output one-hot `corner`=(1,10,12,12) f16 = 2880B (40% of cost) was built by
`Einsum('oc,ncHW->noHW', W, base4)`. Traced over all 266: creg (W[:,1]→color, the region/bg color)
is ALWAYS 0, cfig (W[:,0]→color, figure color) ∈ 1..9, corner is a valid one-hot (max 1 ch hot/cell),
figure-mask == base4[:,0]=folded, region-mask == base4[:,1]. So corner == onehot(vplane) where
vplane = folded*cfig + region (out-of-region cells = 0 = no color, NOT channel-0 — verified expected
out-of-grid is all-zero). REBUILD as value plane (tick51/59):
  - mvec = Einsum('oc,o->c', W, [0..9]) = (cfig, creg=0);  m2 = mvec + [0,1] = (cfig, 1)  [collapse W→2]
  - vplane = Einsum('ncHW,cd->ndHW', base4, m2.reshape(2,1)) = (1,1,12,12) f16 = folded*cfig + region
    (4D einsum output directly — no reshape, tick64 sublever)
  - corner_b = Equal(vplane, [1,2,..,10] as (1,10,1,1)) -> (1,10,12,12) BOOL = 1440B
    THE +1 OFFSET TRICK: compare vs 1..10 (not 0..9) so out-of-region vplane=0 matches NOTHING →
    all-zero one-hot there, no region-And-mask needed (which would cost a 2nd 1440B plane).
  - Pad(corner_b, bool False) -> bool output. Bool Pad needs opset 14 → bump 12→14 + rewrite ReduceSum
    (axes attr→input, the known footgun).
Net: corner 2880 f16 → corner_b 1440 bool + vplane 288 f16 = −1152B; cost 7600→6486. 266/266.
scratch_task109_vplane.py. REMAINING (not taken, invasive): base(2,144)+base4(1,2,12,12) are 576B dup
(Concat→Reshape); could Concat folded/region as (1,1,12,12) on axis=1 directly → drop base ~−576B.
