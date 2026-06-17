# task196 — rectangle-border recolor 1->3: SHIFTED-VALUE-PLANE COLLAPSE (32241 -> 17394, +0.62) [claude-derive]

266/266. `scratch_task196_valplane.py`. The rectangle-detection MORPHOLOGY is UNTOUCHED
(byte-identical); only the fat 10-channel I/O representation collapsed. Grids <=15x15, FIXED
15x15 crop. Broke a 4-dry-pass stall — prior lanes (harness-llm/claude-derive/golfsearch) all
tried to RE-DERIVE the rule; none touched the I/O assembly, which is where the cost lived.

## Rule (unchanged) + how the banked net does it
Recolor color-1 cells that form a rectangular hollow border to color 3 (any non-border color-1
stays 1). The banked net: `col = Conv(onehot, [0,1,1..1])` = BINARY foreground mask (NOT a value
plane!). `n4cnt = Conv(col, cross)`; bad = (n4cnt>2.5 OR n4cnt<1.5) = corners/spurs; 6x dilation
flood (Conv 3x3 -> Cast bool -> Where col) grows the bad region; not_bad = 1-bad6; rect_mask =
col*not_bad = the clean border cells. delta_c=[0,-1,0,1,0..] so output_inner = onehot + rect_mask
*delta_c maps ch1->ch3 (a color-1 rect cell -> 3; a color-3 rect cell stays 3; a color>=2(!=3)
rect cell would light TWO channels = invalid, so the data never has one).

## The collapse (the whole win — head + tail; morphology kept)
COST WAS the four fat 10-ch 15x15 planes: input_inner f32 9000 + input_inner__h16 4500 +
delta 4500 + output_inner 4500 = 22500B. Replaced with a SHIFTED value plane:
  HEAD: vshift30 = Conv(input, ARANGE[1..10]) f32 [1,1,30,30]=3600  -> value = (color+1) IN-grid,
        0 OUT-of-grid (input one-hot is all-zero beyond the true grid). vshift15 = Slice -> 15x15.
        col = Cast(Greater(vshift15, 1.5), f16)  == the SAME 0/1 foreground mask (color>=1).
  TAIL: out_vs = vshift + rect_mask*(4 - vshift)   (rect cell -> 4 = color3 in shifted space).
        Pad 15->30 with 0; Equal(out_vs_u8, PALETTE=[1..10]) -> output (channel c <-> value c+1).

## Key trick: SHIFT-BY-1 makes 0 a FREE out-of-grid sentinel (no in-grid mask, no Where)
The first attempt used ARANGE[0..9] + palette[0..9] and FAILED 89/266: out-of-grid cells WITHIN
the 15x15 crop (grid is only e.g. 9x9) have value 0, and Equal(0, palette[0]) lit channel 0 there
-- but the expected one-hot is ALL-ZERO out-of-grid (incl. ch0). The original avoided this because
its input one-hot has ch0=0 out-of-grid. FIX: shift the value plane by +1 (Conv arange[1..10]) so
in-grid background=1, in-grid color k = k+1, and out-of-grid = 0. With palette=[1..10], value 0
matches NOTHING -> all-zero. This handles BOTH the in-crop out-of-grid band AND the 15->30 pad with
a single pad value 0. No separate in-grid mask, no Where. (Contrast task279/330 where grids were
FIXED-size so a plain sentinel-in-pad sufficed; here grids VARY <=15 so the in-crop band also needs
suppressing -- the shift does it for free.)

## Reusable (-> findings.md)
When collapsing a one-hot-assembly tail to a value plane AND grids are VARIABLE-size inside a fixed
crop box, use Conv(input, arange(1,11)) (color+1) with palette [1..10]: 0 becomes a free sentinel
that suppresses out-of-grid cells both inside the crop band and in the final pad -- avoids the
ch0-lights-out-of-grid bug that a plain [0..9] palette hits. col (foreground mask) = vshift>1.5.


## r210 WIN — crop-front 1x1 value plane + opset 11->14 bump: 17394 -> 14229 (+0.2008) [claude-derive]
`scratch_task196_cropfront.py`. The ARANGE_1_10 1x1 Conv (NOT the spatial 'vshift' halo conv my
old note warned about) -> vshift30 [1,1,30,30] f32 (3600B), SOLE consumer = static Slice[0:15,0:15]
-> vshift15 [1,1,15,15]. Folded to Einsum 'nchw,c,hp,wq,x->nxpq' (input, arange10, crop=eye(30)[:,:15]
shared, ones1). Einsum needs opset>=12, so BUMPED opset 11->14 (grader-accepted). SAFE: t196's ops
(Conv/Slice/Greater/Less/Equal/Cast/Or/Where/Sub/Mul/Add/Pad) are all byte-stable 11->14 (the
migration-sensitive Pad/Slice already moved params to inputs at opset 11). Byte-identical; NOT WALL.
The other 7 Convs (true spatial vshift convs) left untouched. Lesson: re-read the ACTUAL kernel
before trusting a 'spatial/halo/defer' tag.
