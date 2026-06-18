# task022 — marker-aligned piece overlay (cost 17314 -> 4801, +1.28)

Rule: scattered small pieces each contain a 5-marker; output 3x3 = all
pieces overlaid with their 5s at the center. Verified 266/266; overlaps
never conflict off-center, so SUM == overlay; center = 5 always.

The entire transform is ONE dynamic-weight Conv:
  out3 = Conv(X = IV plane (1,1,11,11), W = ch5 mask (1,1,11,11) sliced
  straight off input, pads=1) -> (1,1,3,3)
  out[i,j] = sum over 5-cells of IV[5pos + (i-1,j-1)].
Orientation note: with X=values, W=marker-mask you get offsets in the
natural direction; swapped you get the point-reflection. Center (5*n5)
fixed by a 9-param const-mask Where. Equal palette at 3x3 + bool-Pad free
output. Params 53, memory 4748.

## v3 ADOPTED (cost 1565, was 4801, +1.12) — scratch_task022_overlay2.py
Same one-Conv idea; both conv operands are now DIRECT dummy-operand
einsums "ih,bchw,jw,c,x->bxij" (value plane and 5-marker mask plane at
(1,1,11,11)) — the old build's IV-plane Conv + channel Slice machinery
(~3.2K) is gone. 9 nodes total. Whenever a build slices a channel or
builds IV via Conv(vals9), the einsum plane is strictly cheaper.

## tick62 (claude-derive, 2026-06-17): u8-demote tail, +0.024 (1529 -> 1492). FLOORED.
The two (1,1,11,11) f32 einsum planes t9/t10 (484B each = 968 of 1148 memory) are f32-input-coupled
-> the genuine floor (11x11 is the constant grid size; Conv needs both operands 11x11; einsum output
dtype = f32 input). Only the tail was demotable: Conv output is non-neg ints (color values 0..9
off-center, center overridden to 5) -> Cast Conv->u8, drop the Reshape (keep (1,1,3,3), broadcast
i6/i3 reshaped to (1,1,3,3)/(1,10,1,1)), Where u8, Equal u8 -> bool, bool-Pad. Tail 180->144.
266/266. VERDICT: task is now floored at ~1492 (968B f32 planes irreducible). dry-streak it.
