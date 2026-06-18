# task065 — odd panel pick (cost 28032 -> 9723, +1.06)

Rule: (2k+1)^2 grid, center cross divider, four kxk panels, one differs;
output = the odd panel. k <= 7. Verified 266/266.

Odd-panel statistic: dev_i = sum|4*P_i - (P1+P2+P3+P4)| — base panels score
D, the odd one 3D, so argmax needs no comparisons against a reconstructed
"majority" panel. Panels via clamped double-Gathers onto a 7x7 canvas
(replicated cells masked out of dev by the valid kxk mask). Winner selected
with Equal(dev, max-of-4) weights * panels, summed. V + 100 sentinels;
Equal palette at 7x7; bool-Pad free output. Params 54, memory 9669.

## v2 (r38): 9723 -> 6570 (+0.39)
Mechanical modernization: Conv(vals10)@30 (3600B) + Slice 15x15 (900B)
replaced by the dummy-operand einsum "ih,bchw,jw,c,x->bxij" at
(1,1,15,15) directly (E15 eye costs 450 params, net -3153). Rest of
the odd-panel machinery untouched.

## tick65 (claude-derive, 2026-06-17): assembly-chain u8 demote, +0.043 (6555 -> 6278). FLOORED.
The DEV chain (t45..t67: dev_i = ReduceSum(|4*P_i - sum_P| * validmask), then Max-of-4, Equal) is
f16-LOCKED (negative Subs, Abs, u8 ReduceSum/Max/Min all NOT-impl locally). But the ASSEMBLY chain
is pure non-neg ints (panels 0..9, divider sentinel i9=100, all <=100<255) via Mul/Add/Equal only ->
u8-demoted: added u8 copies of the 4 panels t34..t37 (they still feed f16 dev), retyped the six 0/1
mask casts t69/t72/t76/t80/t84/t87 -> u8, ran t70/73/74/77/78/81/82/85/88/89/90 in u8, Equal(t90 u8,
palette u8) -> bool. 266/266. NOW FLOORED: t13 f32 900 (einsum value plane, input-coupled), t91 bool
490 (final one-hot, irreducible), t14 f16 450 (value plane needed for the f16 dev-chain Gathers,
can't u8 since panels feed dev), dev chain ~1568B f16-locked. 6-dry; sink it.
