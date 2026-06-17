# task312 — row 5s -> col-0 marker (cost 5702 -> 3799, +0.41) [claude-derive]

Rule (verified 265/265): fixed 12x12. Each row carries a marker in column 0 (color 1/2/3/4...);
every color-5 cell in that row is recolored to the row's col-0 marker. All non-5 cells (markers,
background) are kept. Pure per-row broadcast.

## Construction (N=12)
- V crop -> Vh; m5 = (Vh==5). leftcol = Gather(Vh,[0],axis=3) (1,1,12,1).
- outV = Where(m5, leftcol, Vh): the (1,1,12,1) marker column broadcasts across all columns on the
  5-cells; everything else keeps V. value+1, Pad to 30, Equal(palp1).

cost 3799 (params 391, memory 3408) — at N=12 the planes are 288B each, so use Where (ONE select
plane) instead of the 4-plane arithmetic select (m5f/nm5/fill/keep): saved ~1150B (4951 -> 3799).

## Hidden-set assumptions
Fixed 12x12; per-row marker in col 0; recolor row 5-cells to that marker; rows without a col-0
marker have their 5s erased (held 265/265). arc-gen covers marker colors and 5-block layouts.

## Reusable: Where(cond, fillcol, V) with a (1,1,N,1) fillcol broadcasts a per-row value across all
columns on the selected cells in ONE plane — cheaper than matchf*fill + (1-matchf)*V (4 planes) at
larger N. Where with f16 branches IS supported locally (only BOOL-branch Where is missing). Same
idea as task045 but Where-based; prefer Where once N>=11 where plane memory dominates.

## u8 value-chain golf (3799 -> 2455, +0.437, claude-derive, r144-pending). 265/265. scratch_u8_einsum_batch.py
Trivial value-plane: V=Einsum(input) f32 locked -> Vh=Cast(V) -> Equal(Vh,5)=m5 -> Gather
leftcol -> Where(m5,leftcol,Vh) -> +1 -> Pad -> Equal. ALL u8 (Equal/Gather/Where/Add/Pad).
five16->u8 5, one16->u8, palp1->u8. Pure dtype golf.
