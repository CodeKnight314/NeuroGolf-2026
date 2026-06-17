# task118 — fill enclosed color-5 regions with 8 (cost 48453 -> 39472, +0.205) [claude-derive]

Rule: palette {0,2,5}; color-5 cells inside an F-enclosed region recolor to 8
(output palette {0,2,5,8}). Grids up to 28x28. 267/267. WALL task (local-only OK).

## Construction (derive-salvage detector + value-plane tail rebuild)
The fitted enclosure DETECTOR is kept verbatim and is the cost floor (~23K, f32
input-reads): SAB=Conv(input,W1a[2,10,9,9]) 7200 + SE=Conv(input,W1b[1,10,9,9])
3600 + ReduceMax/HardSigmoid gate + Cast->f16 + M=HardSigmoid + Msel=M*sel +
Fh=Conv(Msel,W2[1,2,7,7]). Fh is the fill mask, verified EXACTLY {0,1} but it
fires on non-5 cells too (the original gated it with C5=Gather(input,ch5)).

OLD TAIL (wasteful, ~21600B): 3 input Gathers C0/C2/C5 (3x3600 f32) + F=Cast(Fh)
3600 + fb5=C5*F 3600 + c5m=C5-F 3600, assembled by a 10-way Concat.

NEW TAIL (value plane, ~13000B): `scratch_task118_valtail.py`.
- Vb = Conv(input, [1..10] as [1,10,1,1]) -> in-grid = color+1, OUT-OF-GRID = 0
  (one-hot pad has all channels 0 out-of-grid). The +1 shift means NO occupancy
  mask is needed: palette is [1..10], so out-of-grid value 0 matches nothing ->
  all output channels 0 there (matches expected). This is the key trick.
- VbH=Cast f16; is6=Equal(VbH,6) (color-5 == value 6); fm=Fh*is6; V=VbH+3*fm
  (value 6 -> 9 == color 8). output=Equal(V, palette[1..10] f16) -> FREE (terminal).
GOTCHA: F is NOT confined to color-5; MUST gate by is6 (=is-color-5) or non-5
cells in the region get +3. Folding is6 into Fh avoids re-Gathering C5 (f32 3600).

## Headroom left
Detector is the floor (2 Convs read f32 input = 10800B unavoidable; M/Msel locked
f16 for Conv W2). Re-fitting a smaller detector kernel is the only further lever.
See [[task077]] (same enclosed-fill family — check for the identical Gather/Concat
tail wart).
