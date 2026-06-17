# task068 — unique-color cell gets a 3x3 ring of 2 (BUILT 12589 -> 3387, +1.31, claude-derive)

FIXED 10x10, full palette {0-9}, samesize. MISSING from canon (VIRGIN, original fleet net). 266/266.

## RULE (numpy 266/266)
Exactly one color appears exactly ONCE in the grid (the "unique" color) — true in all 266 examples.
Output = a 3x3 ring of 2s centered on that unique cell, with the center kept as the unique color. If
the unique color IS 2, the whole 3x3 is 2 (32/266 examples). Everything else 0. The unique cell is
never on the border, so the ring never clips. All other input cells are wiped.

## BUILD (3387 = 355p + 3032m; opset 14, f16/uint8) — value-plane Equal-locate, NOT a one-hot crop
- counts = ReduceSum(input, axes=[2,3]) read straight off the FREE "input" tensor (off-grid is
  all-zero so it doesn't pollute counts). isU = Equal(counts,1) & (channel != 0). uval = the unique
  color value = ReduceSum(isU * colorIdx) (scalar). All tiny (1,10,1,1) tensors — costs ~nothing.
- V = cheap value-plane crop (1,1,10,10) f16 via the documented ORT-safe 4-operand einsum
  ih,nchw,jw,c,x->nxij (E10=eye(10,30), pal=arange(0,10)). ucell = Equal(V, uval) -> the single cell.
- ring = MaxPool(ucell, 3x3, pad1). outval = 2*(ring-ucell) + uval*ucell. uint8 Pad-99 re-onehot.
- FIRST build used a one-hot crop Slice(input)->(1,10,10,10): the f32 slice (4000B) + f16 (2000B) +
  channel-weighted product (2000B) floored at 10342. Replacing all three with V + Equal(V,uval) cut
  it to 3387 (+0.9 extra). The one-hot tensor is the trap; never crop all 10 channels if a scalar
  color + a value plane will do.

## NEW primitive (findings.md r122): LOCATE-A-CELL-BY-COLOR-VALUE. To find "the cell of color k"
(k computed at runtime), do Equal(value_plane, k_scalar) on a cheap (1,1,N,N) value-plane crop, NOT a
(1,10,N,N) one-hot crop + channel-weighted ReduceSum. Get the runtime color k cheaply from per-channel
counts = ReduceSum(input,[2,3]) off the FREE input (e.g. unique color = Equal(counts,1), majority =
ArgMax, etc.). Avoids the entire 10-channel cropped tensor (the dominant memory cost).

## HIDDEN-SET assumptions: exactly one unique-count nonzero color; center off-border (no clip).
Principled (verified over 266 incl arc-gen). Virgin net, so a verify-round REVERT costs nothing.

## u8 value-chain golf — 3387 → 2688 (gate +0.2311, claude-derive, r156 queue). 266/266.
`scratch_task68_u8.py`. SCANNER-FRESH MINING: the build's TAIL (outU/padded) was already u8; this
golfs the 7 middle (1,1,10,10) f16 planes. LOCKS: V32=Einsum f32 400B (value source); the tiny index
chain counts/isU0f/isU/uvalC (uvalC = ReduceSum INPUT, f16-locked, off value path). RECOVERS u8:
V=Cast(V32->u8) [flip to=10->2]; ucell=Cast(ucellb->u8); ring=MaxPool(ucell) (u8 OK); ringonly=
Sub(ring,ucell) (nonneg, ring>=ucell dilate); v2=Mul(ringonly,two); vc=Mul(ucell,uval_u8); outval=
Add(v2,vc) (disjoint supports, max 9). INSERT uval_u8=Cast(uval->u8) since uval (ReduceSum out f16)
feeds BOTH Equal(V,.) and Mul(ucell,.). Recolor 'two'->u8. Virgin net -> revert-safe, NEW canon entry.
