# task156 — rect-size interior fill (SOLVED, 265/265)

cost 23303 (blend-wguesdon) -> 4460 (claude-derive,
scratch_task156_sizefill.py), gain +1.65 (day record).

## u8 VALUE-CHAIN golf (4459 -> 3457, +0.26, claude-derive, r143-pending). 265/265. scratch_task156_u8.py
t47 = Pad(t46) [1,1,30,30] f16 1800 dominated; value chain (t16 base -> t40/t41 colour selects
-> t45/t46 Where -> t47 Pad) is integer (palette i3=[1..10]) built by Where/Pad. f16->u8.
SAFETY (general): kept t16 = Cast(t15 f32->f16) as the f32->f16 ROUNDING boundary (f32->u8
TRUNCATES -> would break on a 4.9999 einsum value; f16 rounds to exact int), inserted
t16u=Cast(t16->u8), routed value chain in u8. Conv branch untouched (t17=Equal(t16 f16,i9 f16)
->bool->Cast f16->Conv). i7/i8/i3 -> u8; i9/i10/i14 stay f16. t47 1800->900.

## Rule (verified 265/265)
10x10; two solid 4-rects, ALWAYS separated by an empty row (probed;
never area-tied). Smaller rect's interior -> 1, larger's -> 2.

## Architecture (4460 = 459 params + 4001 B, 10-frame)
- V1 einsum; four = Equal(Vh,5); interior = Conv(ones3x3) == 9.
- Split row: rowany (10,) flags; strictly-above count = MatMul with
  tril(-1); gap = above>0 & flag==0; ArgMax -> s; m1 = iota < s.
- a1 = ReduceSum(four*m1), a2 = total - a1; val1/val2 = scalar Where
  on a1<a2; two Where paints on interior&m1 / interior&~m1.
- Pad 30 (1800B = 40% of cost), Equal pal1.

## tick-dropf16 — 3457 → 3257 (gate +0.06, claude-derive). 265/265.
`scratch_task156_dropf16.py`. The V1 value plane was staged f32->f16->u8: t16=Cast(t15 f32->f16)
[1,1,10,10] 200B was used ONLY to make t16u (u8 value plane) and t17=Equal(t16,i9=5 f16). Both work
on u8 (value plane = colors 0..9, exact). Cast t15->u8 directly (t16u) + Equal(t16u, i9u=uint8(5)) ->
t16 eliminated, -200B. LESSON: look for an f16 plane that exists only as a staging step between an
f32 source and u8 consumers — collapse the f32->u8 cast and skip the f16 middleman.
