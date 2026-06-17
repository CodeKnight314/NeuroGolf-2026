# task 194 — derive log (2026-06-11)

## Rule (verified 266/266)
3x3 -> 6x6 rotation pinwheel: [[G, rot270], [rot90, rot180]].

## New net (1162, 17.94 pts, +0.27 vs 1521 GridSample) — opset 14, 8 ops
KEY: bottom half = rot180(top half), so after top = Concat(G, rot270) one
both-axes reverse Slice builds the bottom — rot90/rot180 never materialize
separately. rot270 = Transpose + col-reverse Slice. Value plane + grid-exact
Equal([0..9]) tail as in task142.

Build: scratch_task194_pinwheel.py (repo root).

## r173 WIN — general u8-conversion sweep: 1162 -> 901 (+gain, claude-derive). 266/266 exact.
`/tmp/u8_convert.py 194` -> dtype-only replica: value/mask/coord planes (range_probe u8-safe, non-neg int <=255) cast to u8, float-only locks (MatMul/Einsum/ReduceSum/Conv/Div/Mod/TopK) kept float, boundary Casts auto-inserted, dual-role consts split. Found by the full u8_convert sweep (scan_dtype heuristic had missed it).


## r219 WIN -- Einsum-crop fold (Slice(input)->Conv[1,10,1,1] -> one cropped Einsum). 901->665, +0.304, claude-derive.
`generic_einsum_crop.py 194`. The old net cropped input to [1,10,Gh,Gw] f32 (the fat crop that
dominated cost) just to feed a 1x1 arange Conv that collapsed the 10 channels to a color plane.
Folded crop+collapse into ONE op: `Einsum('nchw,c,Hh,Ww->nHW', input, convweights, eye, eye)`
-> [1,Gh,Gw] -> Reshape to the old conv-output name; ALL downstream byte-identical. Kills the
10*Gh*Gw*4 B crop for ~Gh*30 eye params. See findings.md 2026-06-16 (the EINSUM-CROP FOLD).
FLOORED for this lever. Function byte-identical -> hidden-safe.