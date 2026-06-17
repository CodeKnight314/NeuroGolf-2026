# task 047 — derive log (2026-06-11)

## Rule (verified 265/265)
9x9, one 8-marker, one 7-marker; each paints its full row+col cross;
cells on BOTH crosses -> 2. Markers never share a row/col in data.

## New net (2182, 17.31 pts, +0.33 vs 3024) — opset 14
Peer floor 1235 NOT reached (eq tail 810 B + profile reads dominate; the
floor probably needs a qualitatively different output assembly). 214 params,
1968 B:
1. **2-bit profile conv**: kernel (1,10,1,9) with ch8 weight 1, ch7 weight 2
   (strides kill extra positions) -> p[r] = R8 + 2*R7 in one (1,1,30,1).
   Bits split: b7 = Greater(p,1.5), b8 = p - 2*b7.
2. **Rank-3 MatMul paints everything**: vals = A(9,3) @ B(3,9) with
   A = [1, R8, R7], B = [p_c, 1-C8, 2-2C7] gives
   on8 + 2*on7 = R8+C8-R8C8 + 2(R7+C7-R7C7) in {0,1,2,3}.
3. Palette [0,99,3@2,...,2@7,1@8] grid-exact; Pad.

## Generalizable trick
Boolean functions of row/col line-masks: any F(R_a[r],R_b[r],C_a[c],C_b[c])
is a low-rank MatMul over the product basis [1,Ra,Rb,RaRb] x [1,Ca,Cb,CaCb]
— write F's polynomial, drop unused basis columns. Cross/line-painting
tasks never need 2-D masks.

Build: scratch_task047_cross.py (repo root).
## f16 dtype golf (claude-derive, r157)
f32->f16 (2182->1804, +0.19). t26=MatMul maxes at 3 -> Equal(t26,i27) f16-exact. LOCK: Conv wts i5/i13 + Conv outputs t6/t14 (input-coupling). Cheapest boundary: cast the SMALL Slices t8/t16 (36B) NOT the Conv outputs (120B). Flip t10/t18 casts f16; consts i0/i1/i2/i21/i27 f16.
Replica of banked net (dtype/sentinel-only, byte-exact) -> hidden-set safe.
