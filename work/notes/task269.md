# task269 — distinct-color zoom (cost 3576, was 5161, +0.37) [claude-derive]

Rule: 3x3 input upscaled kx, k = number of DISTINCT nonzero colors (2-8),
output 3k x 3k. 266/266.

Encoding tricks:
- k = ReduceSum(presence & nonzero-mask).
- V4 = Pad(3x3 chiota-Conv value plane, 1 right/bottom, value=100): the
  100 pad row/col IS the sentinel — idx = Min(Floor(iota30/k), 3) reads it
  for all out-of-grid cells, so zero +100 adds anywhere.
- double Gather straight to (1,1,30,30) (no intermediate canvas, no f16
  Pad): Equal(G2, pal) at 30x30 = free output. Index vectors as int32
  (half the bytes of int64). 114 params.

## u8 VALUE-CHAIN golf (3576 -> 2531, +0.35, claude-derive, r143-pending). 266/266. scratch_task269_u8.py
The whole value chain carries integers {0..9} + sentinel 100 (<256) and is built ONLY by
Gather (dtype-free on the index), so it goes f16->u8: cast t23 (Conv color plane) f16->u8;
t24/t35/t36 inherit u8 through both Gathers; swap pad value i9 (100) and palette i14 ([0..9])
to u8; Equal(t36 u8, i14 u8)->output. t36 1800->900 + t35 240->120 + t24/t23 = -1045B.
The Div/Floor/Min index chain (coord ramps i10/i11 / scale t20) is SEPARATE and stays f16
(fractional). The "Equal at 30x30 = free output" tail was ALREADY the collapse — the win was
just dropping the value plane from f16 to u8 (the prior pass stopped at f16).


## r219 WIN -- Einsum-crop fold (Slice(input)->Conv[1,10,1,1] -> one cropped Einsum). 2531->2292, +0.099, claude-derive.
`generic_einsum_crop.py 269`. The old net cropped input to [1,10,Gh,Gw] f32 (the fat crop that
dominated cost) just to feed a 1x1 arange Conv that collapsed the 10 channels to a color plane.
Folded crop+collapse into ONE op: `Einsum('nchw,c,Hh,Ww->nHW', input, convweights, eye, eye)`
-> [1,Gh,Gw] -> Reshape to the old conv-output name; ALL downstream byte-identical. Kills the
10*Gh*Gw*4 B crop for ~Gh*30 eye params. See findings.md 2026-06-16 (the EINSUM-CROP FOLD).
FLOORED for this lever. Function byte-identical -> hidden-safe.