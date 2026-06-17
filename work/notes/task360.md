# task360 — fold along the line (cost 4287, was 8426, +0.68) [claude-derive]

Rule: 10x9, vertical 5-line at col 4; output 10x4 = left half overlaid with
the MIRRORED right half (max union, zero conflicts). 266/266.

Fixed sizes -> zero scalars: two (1,10,10,4) slices, chiota Convs, f16,
const [3,2,1,0] Gather flip, Max, Equal at 10x4 + free bool-Pad. 47 params,
10 nodes. (Max on VALUE planes; never Max one-hots directly — ch0 bits OR
incorrectly.)

## r171 WIN — EINSUM-VALUE-PLANE swap (4287 -> 1612, +0.978, claude-derive). 266/266.
`scratch_task360_einsum.py`. The banked net's TWO fat f32 slices t9,t10 [1,10,10,4] (1600B each
= 3200B, 75% of cost) + Conv(arange) value planes -> replaced by TWO Einsums
`Einsum('nchw,c,Hh,Ww->nHW', input, arange(10), eyeH[10,30], eyeW[4,30])` -> [1,10,4] f32 each,
NEVER materializing the [1,10,10,4] slice. eyeH (rows 0-9) SHARED. BONUS: the mirror Gather
[3,2,1,0] folds INTO eyeW_right (eyeWr[j,8-j]=1) -> Gather eliminated. Max(vpl,vpr) in f32
(values 0-9 exact), Equal(palette f32 [0..9]), bool-Pad. 572 params, 1040 mem.
