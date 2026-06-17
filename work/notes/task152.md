# task 152 — derive log (2026-06-11)
Identical rule to task142 (3x3 -> 6x6 four-way mirror, verified 267/267);
identical build (1521 -> 1119, +0.31). See work/notes/task142.md.
Build: scratch_task152_mirror.py.

## r173 WIN — general u8-conversion sweep: 1119 -> 885 (+gain, claude-derive). 266/266 exact.
`/tmp/u8_convert.py 152` -> dtype-only replica: value/mask/coord planes (range_probe u8-safe, non-neg int <=255) cast to u8, float-only locks (MatMul/Einsum/ReduceSum/Conv/Div/Mod/TopK) kept float, boundary Casts auto-inserted, dual-role consts split. Found by the full u8_convert sweep (scan_dtype heuristic had missed it).


## r219 WIN -- Einsum-crop fold (Slice(input)->Conv[1,10,1,1] -> one cropped Einsum). 885->649, +0.31, claude-derive.
`generic_einsum_crop.py 152`. The old net cropped input to [1,10,Gh,Gw] f32 (the fat crop that
dominated cost) just to feed a 1x1 arange Conv that collapsed the 10 channels to a color plane.
Folded crop+collapse into ONE op: `Einsum('nchw,c,Hh,Ww->nHW', input, convweights, eye, eye)`
-> [1,Gh,Gw] -> Reshape to the old conv-output name; ALL downstream byte-identical. Kills the
10*Gh*Gw*4 B crop for ~Gh*30 eye params. See findings.md 2026-06-16 (the EINSUM-CROP FOLD).
FLOORED for this lever. Function byte-identical -> hidden-safe.