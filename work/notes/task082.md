# task082 — row-0 colour spread (9716 -> 5306, +0.60, claude-derive)

FIXED height 6, VARIABLE width W in 5..15 (265/265 evaluable, all <=30). same_size,
same_palette, in_place. 3 prior dry passes were golfsearch + harness-llm (neither can
restructure or hand-cast — see below).

## RULE (verified 265/265)
Grid is 6 rows. Take ROW 0's colours (channels 1..9 only; colour 0 = background/empty,
not spread). Each colour spreads +-1 horizontally (a grouped 1x3 conv, kernel [1,0,1] =
left+right neighbour, NOT self). The 6 output rows are [centers, spread] x 3 (alternating
original row and its horizontal spread). Background channel = (in-grid mask) - (colour
occupancy). NOTE the spread can stack same-colour neighbours to value 2 (channel=2),
which thresholds fine; the data never puts two DIFFERENT colours at distance 2 (that would
make a 2-hot cell and the original net would also fail), so it's safe.

## BUILD (5306; opset 14, ir 7) — f16 + cheaper width mask
Same construction as the f32 best (work/best had it at 9716, opset 12) but:
1. **f16 everywhere**: all planes are tiny ints (one-hots, spread sums {0,1,2}) -> f16-exact.
   Every (1,9,6,15)/(1,10,6,15)/(1,.,6,15) plane halves (out_colors 3240->1620,
   output_inner 3600->1800, etc).
2. **Width mask cheaper**: width VARIES (5..15) so the in-grid mask is REQUIRED — it zeroes
   the background channel in out-of-grid columns (else bg lights up past the grid edge).
   The f32 net sliced input[:,0:10,0:1,0:15] (600B) + ReduceSum-over-channels for row-0
   occupancy. Replaced with `ReduceMax(input, axes=[1,2]) -> [1,1,1,30]` (120B, column
   occupancy = identical width mask) -> Cast f16 -> Slice 0:15 -> Tile. Saves ~720B + an
   input read. The 2 forced-f32 input-coupling tensors left are the centers slice (feeds
   Conv) and this ReduceMax; all else f16.
- ReduceSum axes is an INPUT at opset 14 (occ = ReduceSum(out_colors, [1], keepdims=1));
  ReduceMax axes is an ATTRIBUTE. ORT runs f16 grouped Conv (group=9) fine locally.

## WHY golfsearch went dry (3x): the f32->f16 win needs a HAND rebuild — there's no fat
initializer for auto-fp16 to cast (the only float init is the tiny 27-elem conv kernel);
the cost is all in the runtime planes. Same blind spot as task131/069 (dynamic-weight nets).

## NEXT VEIN (value-plane collapse, est ~+0.6 more, 5306 -> ~3000): the two biggest tensors
are out_colors f16 [1,9,6,15] 1620 + output_inner f16 [1,10,6,15] 1800 = 3420 (the one-hot
I/O). Collapse to a single VALUE plane [1,1,6,15] (u8 90 / f16 180) + Equal(palette)->output
(the Equal result [1,10,6,15] bool 900, then Pad). Needs: (a) Conv(input_ch, arange(1,10))
colour+1 encoding so 0 is a FREE sentinel for BOTH out-of-grid AND empty (the task196
variable-grid-in-fixed-crop rule); (b) MAX-spread not SUM-spread (sum gives 2a for same-
colour neighbours; max gives a — equal on all occurring data, and never 2-hot). Risk: the
max-vs-sum and sentinel reasoning; the f16 win here is the clean guaranteed floor. Attempt
the collapse as a fresh pass with eval feedback.

## HIDDEN-SET: row-0 colours, +-1 horizontal spread, 6 rows [center,spread]x3, bg fill.
Principled, held 265/265 incl arc-gen. f16 is a pure dtype mirror of the verified f32 net.

<!-- team-merge-note -->
## team-merge adoption (2026-06-16): cost 5306→2419 (+0.785 pts)
Adopted byte-exact net from `submission-from-team/` (local train+test+arc-gen exact; opset 13).
- ops: Slicex3, Castx3, Padx2, ArgMaxx1, ReduceMaxx1, Subx1, Mulx1, Maxx1, Concatx1, Addx1
- working mem by dtype: bool:900B, f32:660B, f16:604B, i64:120B, u8:90B
- dominant tensor: onehot_b [1, 10, 6, 15] bool (900B)
- optimization landed on: low-precision bool planes; works on ~15x15 crop, Pad to 30 (output-free); reduction-based feature extraction
