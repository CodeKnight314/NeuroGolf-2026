# task279 — recolor enclosing shape to 8: ASSEMBLY-COLLAPSE + dead-f32-tail (26330 -> 16046, +0.50) [claude-derive]

266/266. `scratch_task279_valplane.py`. NOT rebuilt — the banked opset-17 morphology is
UNTOUCHED; only the fat one-hot ASSEMBLY tail was collapsed. VARIABLE grids <=16x16,
input colors {1,9}, output {1,8,9} (NO color 0 anywhere — key fact below).

## Rule (unchanged) + how the banked net actually does it (NOT CC)
Background 9, color-1 shapes; recolor to 8 the ONE shape that forms a closed loop enclosing
9-background (hollow rect), keep open shapes (plus/cross) as 1, color-9 passes through.
The banked net does enclosure WITHOUT connected-components: an 11-step MaxPool DILATION flood
from the border masked to non-shape cells (outside_0..10 = Where(not-shape, MaxPool(prev),0))
marks all background reachable from outside; holes = non-shape AND not-outside; a shape is
"enclosing" iff it touches a hole (near_hole MaxPool). All ops LOCAL (15 MaxPool + Where/Or/
Cast) — the prior "CC-class, floors near cost" verdict was WRONG: it's a fixed-depth flood.

## The collapse (the whole win — tail only, weights untouched)
The morphology runs at 16x16, but the net ASSEMBLED the output one-hot by Concat of 10 channels,
materializing ch1_out + ch8_out + ch9 as f32 (1,1,30,30) = 3*3600B + two u8 30x30 pads = ~12.6KB
just to place 3 colors. Collapsed to ONE u8 value plane:
  vp16 = 1*ch1_keep_h + 8*recolor_2 + 9*ch9_u8   (disjoint masks, u8, 16x16)
  vp30 = Pad(vp16, 16->30, const 0)               (u8 900B)
  output = Equal(vp30, PALETTE)  PALETTE=[99,1,2,..,9] (1,10,1,1) u8
PALETTE[0]=99 SENTINEL is the trick: out-of-grid/padded cells are vp=0 and must be all-channels-0
(the old zero_ch behavior; there are NO real color-0 cells), so making channel-0's palette entry
an unmatchable 99 means vp=0 lights NO channel. Also sliced ch9 30x30->16x16 (data <=16) and
DROPPED the now-unused zero_ch initializer (f32 1x1x30x30 = -900 PARAMS). 26330->16046.

## Hidden-set assumption (NO new risk vs the banked net)
ch9->16x16 assumes hidden grids <=16. But the banked net ALREADY sliced its ch1 path to 16x16
(en_ch1_16=[1,2,16,16]) — so it already assumed <=16; a hidden >16 grid would already have failed
the OLD net. My change only makes the redundant ch9 path consistent — zero added hidden risk.
arc-gen maxes at 16 anyway. (Contrast task004 where the crop-rightsize DID tighten the assumption.)

## Reusable (-> findings.md, reinforces task192/222 ASSEMBLY-COLLAPSE)
Two cuts: (1) any net Concat-assembling a sparse one-hot output (few nonzero channels) via f32/f16
(1,1,30,30) per-channel planes -> collapse to ONE u8 value plane + Equal(palette). (2) When the
output palette OMITS a color (here 0), set that color's PALETTE entry to an out-of-range SENTINEL
(99) so background/out-of-grid value-0 cells match no channel = all-zero — no separate ingrid mask,
no sentinel-pad needed (pad with 0, palette[0]=99). + drop unused initializers (they cost params).
