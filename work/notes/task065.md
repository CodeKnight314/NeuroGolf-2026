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
