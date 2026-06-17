# task 142 — derive log (2026-06-11)

## Rule (verified 266/266)
3x3 -> 6x6 four-way mirror: [[G, flip_h], [flip_v, flip_both]].

## New net (1119, 17.98 pts, +0.31 vs 1521 GridSample) — opset 14, 7 ops
Beats peer floor 1164. 39 params, 1080 B. Value plane (Slice crop + palette
Conv), flips = reverse Slice (starts[2], ends[-4], steps[-1]), two Concats,
Equal vs [0..9] (grid-exact tensor -> color 0 maps to ch0 with NO +1), Pad.
Mirror/tile tasks beat GridSample by skipping the coordinate-grid params and
the (1,10,...) sampled output: stay in the 1-channel value plane until the
final Equal. Siblings task152/194 (also 1521, same class) — same recipe
should apply; 194 needs point-reflection = both-axes reverse Slice.

Build: scratch_task142_mirror.py (repo root).

## r173 WIN — general u8-conversion sweep: 1119 -> 885 (+gain, claude-derive). 266/266 exact.
`/tmp/u8_convert.py 142` -> dtype-only replica: value/mask/coord planes (range_probe u8-safe, non-neg int <=255) cast to u8, float-only locks (MatMul/Einsum/ReduceSum/Conv/Div/Mod/TopK) kept float, boundary Casts auto-inserted, dual-role consts split. Found by the full u8_convert sweep (scan_dtype heuristic had missed it).


## r219 WIN -- Einsum-crop fold (Slice(input)->Conv[1,10,1,1] -> one cropped Einsum). 885->649, +0.31, claude-derive.
`generic_einsum_crop.py 142`. The old net cropped input to [1,10,Gh,Gw] f32 (the fat crop that
dominated cost) just to feed a 1x1 arange Conv that collapsed the 10 channels to a color plane.
Folded crop+collapse into ONE op: `Einsum('nchw,c,Hh,Ww->nHW', input, convweights, eye, eye)`
-> [1,Gh,Gw] -> Reshape to the old conv-output name; ALL downstream byte-identical. Kills the
10*Gh*Gw*4 B crop for ~Gh*30 eye params. See findings.md 2026-06-16 (the EINSUM-CROP FOLD).
FLOORED for this lever. Function byte-identical -> hidden-safe.