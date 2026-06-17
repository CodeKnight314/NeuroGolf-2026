# task296 — 4-corner dominant-color re-onehot (cost 2754 -> 2264, +0.214 r-pending claude-derive). 268/268.

FIXED 5x7 (grid top-left of 30x30; 4 corner regions sliced [1,10,3,3]). Rule: ArgMax over
channels = dominant color of each corner; per cell Max across the 4 corner color planes; re-onehot
that color, Pad to 30.

## THE WIN: RE-ONEHOT TAIL COLLAPSE (not the opset lever). Old tail: maxv(f32) -> Cast int32
(max_i) -> Sub(arange_i) -> Equal(diff,0) -> Cast f32 (eq_f) -> Pad. Collapsed to:
Equal(max_i, arange_i) DIRECTLY (== diff==0) -> drops the int32 diff plane (360); and the Pad
operand eq_f goes f32->f16 (360->180). maxv holds EXACT integer colors 0..9 so this is byte-id.
2 footguns: (1) opset 10 has NO float Equal (added opset 11) -> keep the int32 path
(Equal(max_i,arange_i)), do NOT switch to Equal(maxv,arange_f). (2) opset-10 Pad REJECTS bool
input but ACCEPTS f16 (probe-confirmed) -> Cast eq_bool->f16 (not bool); declare the (free) graph
output f16 to match (non-f32 outputs are fine, thresholded >0 like bool-output nets). Dropped dead
zero_i init. builder: scratch_task296_retail.py. Function byte-identical -> hidden-safe.

## r219 WIN — Einsum value plane replaces the 4 fat channel-slices (2264 -> 891, +0.93, claude-derive). 268/268.
`scratch_task296_einsum.py`, opset 14 fresh build.

The OLD net's dominant cost was the FOUR `[1,10,3,3]` f32 quadrant slices — 4*360 = **1440B =
64% of cost 2264** — because each slice carried all 10 channels just to be ArgMax'd to a color.
Collapse the channels AND crop in ONE op (V1-domain trick):
`val = Einsum('nchw,c,Hh,Ww->nHW', input, arange10, eye7, eye7)` -> `[1,7,7]` f32 (196B), each
cell = sum_c c*onehot = its color (== ArgMax for one-hot input; all-zero cell -> 0, same).
Then Slice the 4 corner 3x3 quadrants from THAT small plane (4*36=144B), `Max` the four
(no u8/local-fp16 Max kernel -> keep f32), Reshape [1,1,3,3], Cast int32, `Equal(arange_i)`
re-onehot, Cast **u8**, Pad u8 -> u8 output. ONE shared `eye7[7,30]` (210 params) crops both
axes (rows 5,6 unused — input is 5 tall — but sharing beats eye5+eye7).

cost 891 = ~270 params (eye7 210 + aranges 20 + slice consts ~40) + ~620 mem. FLOORED for this
construction; the 210-param eye7 is the irreducible price of the channel collapse.
GENERAL LEVER: a net that ArgMax's several fat `[1,10,h,w]` channel-slices is paying 360B/slice
for channels it immediately collapses — replace with one Einsum value plane and slice the
colors. (cf task114 same Einsum-crop trick.)
