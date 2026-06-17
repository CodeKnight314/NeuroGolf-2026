# task143 — recolor one shape by shape-match (EXAMINED, HARD — not built) @19441
FIXED 10x10. Multiple colored shapes (colors 1,5,6,7,8...); output recolors exactly ONE shape
(in the seen example the color-6 staircase -> 5) and leaves the rest. The recolor target/source
is selected by a per-shape property (shape congruence / odd-one-out), which needs connected-components
+ shape comparison. CC-class = construction floors near current cost. Skip unless a CC-free invariant
(e.g. a fixed color map like 6->5) is found — CHECK: is it always "color 6 shape -> color 5"? If a
fixed global color substitution holds across all 266, this becomes a trivial channel-swap (huge win).
TODO next visit: test the hypothesis `output = input with color 6 recolored to 5` over all 266 first.

## UPDATE (06-14): fixed-remap hypothesis RULED OUT — `6->5 global` only 34/266. Diff-cell transitions
## are ALL `X->5` for every X (4->5,2->5,7->5,6->5,...): exactly ONE shape is recolored to 5, source color
## varies per example, selection needs shape analysis (CC). Confirmed HARD. Don't re-test the remap.

<!-- team-merge-note -->
## team-merge adoption (2026-06-16): cost 19441→8369 (+0.843 pts)
Adopted byte-exact net from `submission-from-team/` (local train+test+arc-gen exact; opset 13).
- ops: ReduceSumx3, Slicex2, Convx2, Equalx2, Andx2, Castx2, Tilex1, ReduceMaxx1, Padx1, Wherex1
- working mem by dtype: f32:7100B, bool:1127B
- dominant tensor: cand [1, 9, 10, 10] f32 (3600B)
- optimization landed on: low-precision bool planes; works on ~1x1 crop, Pad to 30 (output-free); reduced-channel intermediate C=9; Einsum/Conv value-plane collapse; reduction-based feature extraction
