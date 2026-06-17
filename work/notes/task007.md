# task007 — anti-diagonal period-3 tiling (cost 5058 -> 3368, +0.41) [claude-derive]

Rule (verified 266/266): fixed 7x7. The grid is an anti-diagonal periodic pattern of period 3 —
out[i,j] depends only on (i+j)%3. The input is a PARTIAL copy (some cells blanked to 0); the
output is the completed full tiling. The 3 pattern colors are recovered from whatever copies the
input does show.

## Construction (N=7; the (i+j)%3 classes are CONSTANT masks because the grid is fixed-size)
- V crop-Einsum (1,1,7,7) -> Vh. C0,C1,C2 = constant (i+j)%3 partition masks (1,1,7,7).
- pv_k = ReduceMax(Vh * Ck) over both spatial axes -> the pattern color of class k (max recovers
  the nonzero copy; blanks contribute 0). outV = pv0*C0 + pv1*C1 + pv2*C2 (the classes partition
  the grid, so each cell gets its class color). value+1, Pad to 30, Equal(palp1).

cost 3368 (params 386, memory 2982) — the 1800B Pad dominates; everything else is a (1,1,7,7)=49
elt plane. The win is the crop from 30x30 to N=7 (the old net tiled on the full frame).

## Hidden-set assumptions
Fixed 7x7; period exactly 3 (held across all 266 — checked the minimal consistent period is 3 for
every example); each (i+j)%3 class has >=1 nonzero copy in the input and no intra-class color
conflict (so max recovers it). arc-gen covers pattern colors and which cells are blanked.

## Reusable: FIXED-PERIOD LATTICE TILE. When a fixed-size grid is periodic with a CONSTANT period
P (verify P is constant across all examples first!), the residue-class masks ((i+j)%P, i%P, j%P,
or (i%P,j%P)) are compile-time constants. Recover each class's value with ReduceMax(V*classmask)
and re-lay it with Sum_k val_k*classmask_k — no data-dependent modulus needed. Only works when P
never varies; a variable period would need a data-dependent modulus (hard).

## u8 value-chain golf (3368 -> 1975, +0.534, claude-derive, r144-pending). 266/266. scratch_task007_u8.py
V=Einsum(input) f32 locked; downstream is Vh=Cast(V) -> 3x Mul(Vh,Ck{0,1})/ReduceMax/Mul ->
Add chain -> +1 -> Pad -> Equal. Range-probe: all non-neg ints <=10, NO Sub (no underflow),
no overflow. Cast(V->u8) + C0/C1/C2{0,1}->u8 + one16->u8 + palp1->u8. u8 Mul/Add/ReduceMax OK.
