# task389 — '5-region -> other colour, other -> bg' == channel 3-cycle (1510 -> 309, +1.59)

266/266. `scratch_task389_recolor.py`. claude-derive 2026-06-14. The cheapest recolor
variant: a fixed 3-cycle, no (10,10) planes at all.

## Rule (numpy-verified 266/266 incl. assumptions)
Every grid is exactly TWO colours: 5 (always present) + one other X; NO background 0.
Output recolours 5->X and X->0 (the 5-shape survives painted X; the X-region becomes bg).
Verified: 5 always present, exactly one other non-0 colour, 0 never in input (all 266).

## The win: bijective recolour with a guaranteed-empty drain channel
out[X]=in[5], out[0]=in[X], out[5]=empty. Because input channel 0 is ALWAYS empty (no bg in
input), it's a free drain: perm = identity except perm[0]=X, perm[X]=5, perm[5]=0 -> ONE
Gather(input, perm, axis=1), output FREE. perm built with Where on the index vector (no
(10,10) matrix like task203): X = ReduceSum(arange * present * valid05); then
Where(idx==0, X, .) / Where(idx==5, 0, .) / Where(idx==X, 5, .). All (10,) f16 + bool. cost
**309** = params 47 + mem 262 (vs task203's 1664 — no count-rank (10,10) planes needed here).

## Key generalisation of the 3-cycle drain
When a recolour map is injective on the PRESENT colours and there exists a provably-empty
channel (here: 0 never appears in input), the "extra" output channels (incl. the vacated
source) can all be perm'd to that empty channel -> pure Gather, no merge, no (10,10) matrix,
no f32 (Gather is dtype-agnostic on the index). This is the cheapest possible recolour shape.

## Hidden-set assumptions
Exactly {5, X} present, X in 1..9\{5}, no bg 0 (so channel 0 is a safe drain). If the hidden
set ever has a bg-0 cell, the drain breaks (verify round would REVERT). Robust otherwise.

## Reusable (-> findings.md "RECOLOR = channel Gather", empty-drain 3-cycle sub-case).

## r173 WIN — general u8-conversion sweep: 309 -> 290 (+gain, claude-derive). 266/266 exact.
`/tmp/u8_convert.py 389` -> dtype-only replica: value/mask/coord planes (range_probe u8-safe, non-neg int <=255) cast to u8, float-only locks (MatMul/Einsum/ReduceSum/Conv/Div/Mod/TopK) kept float, boundary Casts auto-inserted, dual-role consts split. Found by the full u8_convert sweep (scan_dtype heuristic had missed it).
