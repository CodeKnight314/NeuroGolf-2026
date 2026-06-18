# task245 — center color-2 shape in color-3 anchor bbox (cost 26588 -> 5484, +1.58, r86-pending)

Rule (verified 267/267): only colors {2,3}. Color 2 = mover shape, color 3 = anchor (usually 4
corner pixels marking a bbox). Translate the color-2 shape so its bbox center coincides with the
color-3 bbox center; anchor kept in place, everything else is background. Offsets are ALWAYS
integer: dr = ((a1+a2)-(r1+r2))/2, dc = ((b1+b2)-(c1+c2))/2 where (r,c) = mover bbox, (a,b) =
anchor bbox.

## Construction (N=10 — grids <=10x10; banked net wasted the 30x30 frame)
Identical shift-matrix machinery to **task008** (see notes/task008.md), only the displacement
formula differs (center-align instead of slide-to-contact, and no axis selection):
- value+1 crop Vp1; mover = (Vp1==3), anchor = (Vp1>=4).
- 8 bbox corners via ArgMax(occupancy)/ReduceMax(iota*occupancy), all f16.
- dr = ((ar0+ar1)-(mr0+mr1))*0.5, dc = ((ac0+ac1)-(mc0+mc1))*0.5 (exact integer in f16).
- constant diff[i,j]=j-i matrix: Srow=Equal(diff,-dr), Scol=Equal(diff,dc); two Einsums translate.
- outp1 = Vp1 + 2*(shifted - mover); Pad to 30; Equal(palp1) -> output.

At N=10 the Pad-to-30 plane (1800B) dominates; total memory 5030 -> +1.58. Confirms the crop law:
**a clean rigid-translation rule on a small grid is a huge win regardless of the legacy net's
size** (this one was 26588, a 3-pass "local rotation" net — actually just a centering translate).

## Hidden-set assumptions
Only colors {2,3} (held 267/267); offsets always integer (centering is exact); mover stays
in-grid after centering. arc-gen covers shape/position variety.

## Reusable: the task008/245 shift-matrix translate is now a primitive — any "move one shape by a
computed integer (dr,dc)" task can reuse Srow=Equal(diff,-dr)/Scol=Equal(diff,dc) + the value+1
output collapse. Candidates: task228 (4-cell 180 eject — harder, per-cell).

## u8 padded-only (r149-prep): 5484 -> 4684 (+0.157, claude-derive)
Shift chain locked: shifted=Einsum(trow,Scol) NO u8 kernel; sm=Sub(shifted,M2f)[-1,1] + sm2=Mul
(sm,2)[-2,2] NEGATIVE -> stay f16. FINAL outp1=Add(Vp1h,sm2)[0,4] non-neg -> INSERT outp1u=Cast
(->u8), padded=Pad(outp1u) u8 (pad const 0), palp1->u8. Only padded 1800->900 recovers (rest tiny
coord/ArgMax planes). 267/267 byte-exact. builder scratch_task245_u8.py.

## EQUAL-FOLD of mover mask (claude-derive) — 4684 -> 4484, +0.0436. 267/267.
M2 = And(Greater(Vp1,2.5), Less(Vp1,3.5)) == (Vp1==3) since Vp1 is integer-valued (color+1).
Folded to Equal(Vp1, 3.0 f32); dropped g2+l3 (two bool planes) + 2 nodes. Same lever as t008.
