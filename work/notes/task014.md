# task014 — extract the odd (minority-color) panel (SOLVED, 266/266)

cost 24123 (golfsearch) -> 13733 (claude-derive,
scratch_task014_oddpanel.py), gain +0.56.

## Rule (derived from data, numpy-verified 266/266)
Input up to 25x25, several blank-separated panels, EXACTLY two
nonzero colors (a majority across most panels, a minority in one).
Output = the bounding box of the MINORITY color, moved to the origin
(dynamic output size up to 17x18). No panel segmentation needed —
the minority color only occupies its own panel, so its bbox IS the
odd panel, and the panel contains only that color + 0s.

## Architecture (13733 = 124 params + 13610 B, 30-frame, NO Pad)
- Built directly at 30x30: the output canvas is 30x30 and the panel
  sits at the origin, so no einsum/Pad. params just 124.
- Minority CHANNEL = ArgMin over channels of masked counts: counts =
  ReduceSum(input,[2,3]); mask out channel 0 and zero-count channels
  to BIG; ArgMin -> oddIdx. (Avoids ReduceMin-then-Equal ties.)
- Its plane = Gather(input, oddIdx, axis=1) -> (1,1,30,30) f32. ONE
  cheap channel read; the earlier input*onehot multiply made a
  (1,10,30,30)=36000B plane and blew cost to 54139 — DON'T do that.
- bbox (r0,c0,r1,c1) from that plane; shift to origin by two
  index-offset Gathers (idxR=clamp(iota+r0), idxC) on the BOOL mask.
- inPanel = (iota<=r1-r0)&(iota<=c1-c0). Vpanel = oddIn ? oddval+1 :
  (inPanel ? 1 : 0); empty panel cells -> V=1 -> channel 0; outside
  -> V=0 -> no channel. output = Equal(Vpanel, palette).

## Footguns
- NEVER materialize input*channel-onehot (1,10,30,30 = 36000B). Use
  Gather(input, idx, axis=1) for a dynamic channel, or a 1x1 Conv.
- The f32 channel plane (3600B) + two Where planes (1800 each) + ~5
  bool planes (900) are the floor for this 30-frame extract (~13K).
- ArgMin/ArgMax on the channel axis = attribute axis=1.

## Hidden-set assumptions
- Exactly two nonzero colors; minority confined to one panel; its
  bbox = output, placed at origin. Holds on all 266 (in <=25x25,
  out <=17x18).
