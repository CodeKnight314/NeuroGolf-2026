# task278 — adjacent-pair rings (SOLVED, 265/265)

cost 21637 (nemotron) -> 9510 (claude-derive,
scratch_task278_pairring.py), gain +0.82.

## Rule (verified 265/265)
<= 18x18. 2-cells with a 4-adjacent 2 (clusters) get a 3-ring =
3x3 dilation painted 3 on empty cells; isolated 2s untouched.

## Architecture (9510 = 582 params + 8928 B, 18-frame)
V1 einsum; cross-Conv adjacency; And(two, adj>0); MaxPool3 dilation;
ring = dil & empty; one Where; Pad 30; Equal pal1.

## u8 value-chain golf — 9510 → 7315 (+0.2624, claude-derive, r154 queue). 265/265.
`scratch_task278_u8.py`. Fixed 18×18. LOCKS f16/f32: t10=Einsum f32 (value source); t13=Cast(bool
→f16) IS the Conv t14 input (u8 Conv no kernel) → stays f16; t14=Conv f16. RECOVERED u8 (ints {0..4},
t11=color+1, 0=oog/pad sentinel): t11=Cast(t10→u8); t17=Cast(t16→u8)→t18=MaxPool(t17u) (u8 OK);
t22=Where(t21,i8u,t11u); t23=Pad(t22u) 1800→900 (pad 0 sentinel); output=Equal(t23u,i3_u8=[1..10]).
Consts i3/i6=1/i7=3/i8=4→u8; i5=0.5 DUAL → keep f16 (t15 Greater on Conv-out t14) + split i5u=0
(THRESHOLD COLLAPSE, t18 nonneg int). Scanner +0.263 was ACCURATE here (locks don't touch the value
tail). Hidden-safe dtype-only rewrite.
