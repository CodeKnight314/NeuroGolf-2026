# task324 — diagonal marker ray (in_place_transform, 20-frame)

## Pass (claude-derive) 16030 -> 15430, +0.0381 [scratch_task324_u8max.py]
U8-WHERE-MAX. The net combined two blended u8 ray planes via an f16 Max: t59/t61/t64/t66 (all u8,
Mul of u8 masks) were cast UP to f16, Added (t62/t67 f16), Maxed (t68 f16), then cast DOWN to u8 --
an f16 round-trip done only because u8 Max has no local ORT kernel. Replaced with the identity
Max(a,b) == Where(Greater(a,b), a, b): t62=Add(t59,t61) [u8], t67=Add(t64,t66) [u8],
t68_gt=Greater(t62,t67) [bool], ng_c_t68_u8=Where(t68_gt,t62,t67) [u8]. Exact max, all u8/bool,
locally verifiable. (Add-only substitution failed 207/266 — supports overlap, the max is genuine.)
Remaining floor: t12 (1,1,20,20) f32 1600B Einsum reader; t83 (1,1,30,30) u8 900B pad;
t31/t77 f16 800B Conv-coupled (Conv needs f16 input). 266/266.
