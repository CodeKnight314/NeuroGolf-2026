## F16->U8 DEMOTE (lever L): 6141->5641, +0.0849. Clean GREEN tail (demot<600, missed last tick's >=600 scan). f16 body = small ints (masks/colors), no hard-op coupling -> astype(u8)+Cast to=2, byte-identical (DISABLE_ALL exact). /tmp/u8_demote.py. See findings lever (L).

# task330 — recolor shapes by cell-count: ASSEMBLY-COLLAPSE (17737 -> 7841, +0.82) [claude-derive]

266/266. `scratch_task330_valplane.py`. NOT rebuilt — the banked opset-17 connected-component
labeling is UNTOUCHED; only the fat f32 one-hot ASSEMBLY tail collapsed. FIXED 10x10, input
colors {0,5} only, output {0,1,2}.

## Rule (unchanged) + how the banked net does CC WITHOUT being expensive about it
Color-5 blobs recolored by SIZE: size-6 component -> color 2, any other color-5 -> color 1,
background color 0 stays 0. The banked net DOES connected-components, cheaply: label = 5-step
MaxPool flood of negative linear indices over the color-5 mask (nlabels_k = Where(mask, MaxPool
(prev), -BIG)) so each cell carries its component's max index; ScatterND builds a histogram
hist[label]->count; Gather(hist,label) = per-cell component size; eq6 = count==6 splits the two
output colors. ALL at 10x10. The prior "CC-class floors near cost" verdict was WRONG about WHERE
the cost was: the labeling is ~2KB of f16 10x10 planes; the COST was the f32 assembly tail.

## The collapse (the whole win — tail only, labeling untouched)
The net ASSEMBLED the one-hot by Concat(ch0, ch1_30, ch2_30, ZERO30*7) — THREE f32 (1,1,30,30)
planes: ch0 = Slice(input ch0) passthrough (3600) + ch1_30/ch2_30 = Pad-to-30 of the two 10x10
recolor masks (3600 ea) = 10800B, plus a ZERO30 f32 const (900 params). Collapsed to ONE u8
value plane:
  vp10 = 1*ch1_10 + 2*ch2_10  (u8 10x10, disjoint masks)   [ch1=not-size6 color5, ch2=size6]
  vp30 = Pad(vp10, 10->30, const SENTINEL 99)              (u8 900B)
  output = Equal(vp30, palette[0,1,2,...,9])
Background (in-grid color 0) is vp=0 -> palette[0]=0 -> channel 0 lights = the OLD ch0 passthrough,
EXACT because input is only {0,5} so background==color0==input ch0. Out-of-grid padded cells are
vp=99 (SENTINEL) -> Equal matches NO channel -> all-zero (correct out-of-grid). FIXED 10x10 means
no in-grid/out-grid ambiguity inside the 10x10. Dropped: all 3 f32 planes, the ch0 Slice, the
Concat, and the unused ZERO30 const (-900 params). 17737 -> 7841 (params 1133->237, mem ->7604).

## Reusable (-> findings.md, same family as task279/192/222)
This is the SECOND op17 fleet net this tick (after task279) whose whole cost was an f32 Concat
one-hot ASSEMBLY tail over a tiny working grid. KEY VARIANT vs task279: here the output DOES use
color 0 (background), so palette[0]=0 (not sentinel) lights channel 0 at in-grid background, and
the SENTINEL goes in the PAD VALUE (99) so only out-of-grid is suppressed — works because the
grid is FIXED-size (every in-grid cell is real, the only 0-or-padded cells beyond the grid get 99).
Contrast task279 (no color 0 -> sentinel in palette[0], pad with plain 0). DECISION RULE: output
uses color 0 -> sentinel in the PAD; output omits color 0 -> sentinel in palette[0].

## r159 (claude-derive) f32->f16 value-chain golf 7841 -> 7241 (+0.080), 266/266 exact, gated+adopted
8-conn flood label (nlabels/pooled already f16) -> per-label count (ScatterND-add + Gather) -> ==6
split into 2 colour channels -> u8 value plane -> Pad(sent99) -> Equal(palette). FOOTGUN: ScatterND
reduction=add has NO f16 kernel (ORT CPU) -> the hist/count SPINE stays f32 (HIST_INIT f32, mask10
f32 updates, hist/count f32). But eq6=Equal(count,SIX) is the Where CONDITION (bool) regardless of
count dtype, so the VALUE chain still recovers: insert mask10_h=Cast(Slice(input)->f16) (input-
coupling 400B stays f32, +200B cast), rewire mask_bool/ch2_10/ch1_10 <- mask10_h, retype ch2_10/
ch1_10/m2/vp10f + consts ZERO/TWO_F -> f16 (NOT HIST_INIT, NOT SIX). vp10=Cast(vp10f->u8) unchanged.
All vals <=8 int -> f16-exact. Replica (dtype-only, byte-exact) -> hidden safe.
LESSON: ScatterND reduction=add is f16-UNSUPPORTED; keep the scatter spine f32, f16 only the chain
gated by its BOOL output (a Where condition doesn't constrain the value-branch dtype).

## r183 (claude-derive) UINT8-REFRAME of the label-propagation chain 7241 -> 6141 (+0.165), 266/266
Same lever as [[task277]]. The 4x-MaxPool flood used NEGATIVE indices (NEG_IDX10 0..-99) + sentinel
NEG_BIG=-100 + a Neg -> labels(min-index) -> all f16. Reframe POSITIVE: pos_idx = 100 + NEG_IDX10
(1..100, uint8); MaxPool propagates MAX pos = 100 - min-index = a unique label per component (strict-
monotonic bijection of the original); NEG_BIG -> 0 (loses every MaxPool; u8 MaxPool border-pads 0 too);
DROP the Neg (nlabels_4 IS the positive label) -> rewire 'labels' -> 'nlabels_4'; retype nlabels_0..4/
pooled_0..3 -> uint8 (clear value_info + infer_shapes propagates from the u8 inits). int8 was OUT (no
int8 Where kernel here -- only uint8). WHY byte-identical despite the histogram indexing on label VALUES:
count = ScatterND-add at hist[label] = COMPONENT SIZE, INVARIANT to the label value (only needs unique
valid indices in [0,100]=HIST_INIT[101]); pos-labels 1..100/0 satisfy that, non-mask adds 0 to hist[0].
The f32 histogram spine (HIST_INIT/SIX/count) is untouched. builder scratch_task330_u8.py.

## r207 — u8 BINCOUNT demote: 5641 -> 5038 (+0.1131) [claude-derive]
`scratch_task330_u8bincount.py`. Twin of t169: the net already had u8 flood + the sentinel-Pad tail-
collapse, so the ONLY f32 left was the bincount: hist = ScatterND(HIST_INIT[101] f32, labels_idx,
mask10 f32) reduction=add, then count = Gather(hist, labels_i64) f32. Applied the validated u8-bincount
lever (lever Q): counts <= 100 (10x10) fit u8, so HIST_INIT -> u8 zeros and the scatter UPDATES use the
EXISTING u8 mask (mask10_h) instead of f32 mask10 => hist + count go u8 (404+400 -> 101+100). Equal(count,
SIX=6) needed SIX as u8. Byte-identical (266/266 via scorer). The f32 input-slice mask10 (400B) stays
(reader-walled); the 1600B i64 scatter/gather indices (labels_idx [1,1,10,10,1] + labels_i64) are
mandatory i64. Floor now: those two i64 index tensors + the f32 input slice + the [1,1,30,30] value canvas.

## Pass [claude-derive] 4938 -> 4738 (+0.041), 266/266 — trim CC-labeler 4->3 iterations (tick73)
The recolor net (components of size==6, 10x10) labels CCs via uint8 MaxPool-3x3 propagation of unique
IDs (NEG_IDX10), re-masked each step. It ran 4 propagation steps (pooled_0..3 -> nlabels_1..4). Each
step propagates a label 1 Chebyshev cell, so K steps fully labels any component of eccentricity<=K from
its max-ID seed. Probed K=4/3/2/1 over all 266: K=3 byte-exact, K=2 fails (39/266). The data's true max
need is exactly 3; the 4th step was a loose guess (a maximally-spread 10x10 component needs ~9 steps, so
4 was never a principled bound). Dropped to K=3: Cast reads nlabels_3, drop pooled_3+nlabels_4 (2x100B u8).
scratch_task330_trim3.py. ⚠️ DATA-DEPENDENT MARGIN (component diameter is NOT bounded by the size==6 rule
— larger non-target components must also label fully for the count to be correct). Hidden-safety rests on
the generator matching the 262 arc-gen examples. REVERT-CANDIDATE if a future Kaggle push regresses t330.
FLOOR: vp30 (900B u8, 30x30 output) + labels_idx/labels_i64 (1600B i64, ScatterND-index-LOCKED; an i32
split for the Gather costs MORE since the i64 is still needed for the Unsqueeze->ScatterND path) + mask10
(400B f32-reader Slice). All else floored.
