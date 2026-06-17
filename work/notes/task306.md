# task306 — period-10 completion (SOLVED r49 session: 64169 -> 16434, +1.36)

RULE (read off the 10-node banked graph): grids 19x{9,19,29} are
period-10 periodic (both axes, 9-cell blocks + separator lines);
output = every cell unioned with its period-10 translates (gap fill).
No cross-translate color conflicts in 265/265 -> union == MAX of the
value plane over translates.

ONNX (16434 = 34p + 16.4Km, scratch_task306_period.py): V/Occ 1x1
Convs; Vu = MaxPool(Vh, kernel 3x3, DILATIONS [10,10]) -> (1,1,10,10);
Tile 3x3; V3 = Vt*Occh + Occh; Equal pal(1..10). 8 nodes of payload.
Banked burned 36000B on a (1,10,30,30) f32 Tile + grouped dilated
convs per channel. MaxPool-with-dilations = per-position max over a
strided lattice — remember it for any periodicity task.

## u8 chain (r148): 16434 -> 11834 (+0.328, claude-derive)
8-node period-10 net. t4=Conv(input,i0) value[0,9] + t6=Conv(input,i1) occ[0,1] are Conv-output
LOCKED f32 (3600B each; f16 needs an 18000B f16-input plane = net loss). The f16 chain t5/t7/t8/t9/
t10/t11 is pure MaxPool/Tile/Mul/Add (ALL u8-kernel): flip t5=Cast(t4->u8) & t7=Cast(t6->u8) DIRECT
f32->u8 (Conv-of-onehot=exact ints), u8 t8-t11, i2 pal->u8. 5x1800 f16 + 200 -> halve = -4600B.
265/265 byte-exact. CFG in scratch_u8_einsum_batch.py.

## r208 WIN — lever P2 strip-rebuild the occupancy plane: 11834 -> 8524 (+0.3281) [claude-derive]
`scratch_p2_occ.py 306 t6 t7 i1`. t6=Conv(input, ones) = occupancy [1,1,30,30] f32 (3600B = ~30% of this
small net), sole consumer Cast->u8 t7 (mask feeding Mul/Add recolor). Rebuilt t7 = Mul(Cast(ReduceMax(
input,[1,3])->u8), Cast(ReduceMax(input,[1,2])->u8)) from two presence strips (ARC grid = solid rectangle
=> occupancy separable). Drops the 3600B plane for ~300B. Byte-identical (266/266 ready via scorer.evaluate)
=> hidden-safe. Big relative win because the plane was a large fraction of a small net.

<!-- team-merge-note -->
## team-merge adoption (2026-06-16): cost 8524→2290 (+1.314 pts)
Adopted byte-exact net from `submission-from-team/` (local train+test+arc-gen exact; opset 16).
- ops: Slicex6, Wherex5, Castx2, Concatx2, Convx1, Equalx1
- working mem by dtype: u8:1561B, f32:520B, bool:50B
- dominant tensor: outmap [1, 1, 30, 30] u8 (900B)
- optimization landed on: low-precision u8 planes; works on ~1x1 crop, Pad to 30 (output-free); reduced-channel intermediate C=1; Einsum/Conv value-plane collapse
