# task315 — 2-mask fractal stamp (cost 1483, was 2305, +0.44) [claude-derive]

Rule: 3x3 -> 9x9, the whole pattern stamped at each tile whose input cell
is 2. 266/266.

ONE strided ConvTranspose: ConvT(ch2-mask (1,1,3,3), chiota-value kernel,
strides 3) -> (1,1,9,9); Equal at 9x9 + free bool-Pad. 8 nodes, 43 params.
(Replaces the previous two-driver Concat ConvT free-output design — the
bool-Pad finish made the simpler net cheaper.)


## r219 WIN -- Einsum-crop fold (Slice(input)->Conv[1,10,1,1] -> one cropped Einsum). 1483->1247, +0.173, claude-derive.
`generic_einsum_crop.py 315`. The old net cropped input to [1,10,Gh,Gw] f32 (the fat crop that
dominated cost) just to feed a 1x1 arange Conv that collapsed the 10 channels to a color plane.
Folded crop+collapse into ONE op: `Einsum('nchw,c,Hh,Ww->nHW', input, convweights, eye, eye)`
-> [1,Gh,Gw] -> Reshape to the old conv-output name; ALL downstream byte-identical. Kills the
10*Gh*Gw*4 B crop for ~Gh*30 eye params. See findings.md 2026-06-16 (the EINSUM-CROP FOLD).
FLOORED for this lever. Function byte-identical -> hidden-safe.

<!-- team-merge-note -->
## team-merge adoption (2026-06-16): cost 1247→1067 (+0.156 pts)
Adopted byte-exact net from `submission-from-team/` (local train+test+arc-gen exact; opset 18).
- ops: Slicex2, Castx2, ArgMaxx1, Tilex1, Resizex1, Mulx1, Equalx1, Padx1
- working mem by dtype: f32:468B, u8:252B, bool:243B, i64:72B
- dominant tensor: mask_f [1, 1, 9, 9] f32 (324B)
- optimization landed on: low-precision u8 planes; works on ~3x3 crop, Pad to 30 (output-free); reduced-channel intermediate C=1; reduction-based feature extraction
