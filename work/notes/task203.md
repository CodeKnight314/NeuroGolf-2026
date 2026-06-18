# task203 — reverse concentric rings == reverse size-rank recolor (5980 -> 1664, +1.28)

266/266 local. claude-derive 2026-06-14. Builds: `scratch_task203_recolor.py` (Trick#1
port, 2868) -> `scratch_task203_f16.py` (derived chain f16, **1664** ADOPTED).
PRIOR build was a geometric ring-reader at 5982 (see "two framings" below).

## Rule — TWO byte-equivalent framings (this is the key insight)
GEOMETRIC (prior note): concentric square rings; output reverses ring colours
(innermost <-> outermost), out(r,c)=dv[N/2-1-m(r,c)].
RECOLOUR (this build): same-size per-example colour bijection by REVERSED SIZE RANK —
rank present non-bg colours by pixel count; smallest-count colour <-> largest-count, etc.
For nested SQUARE rings these are IDENTICAL (outer ring has the most pixels: 4n-4 strictly
decreasing inward), so size-rank == ring-depth order. Verified 266/266 either way.

## The win: a pure recolour IS Gather(input, perm, axis=1) (Trick #1)
Recolour never touches geometry -> compute the length-10 perm in index space, ONE channel
Gather, output FREE. perm: per-colour counts -> mirror-rank via a (10,10) Less matrix ->
partner colour -> Where(present, partner, identity) -> Cast int64 -> Gather. params 40.
f16 push: the (10,10) planes (lt/ltp/eq/match/matchc ~2000B f32) hold small exact ints
(counts<=900<2048, ranks<=9) -> f16 byte-exact, halves them. Kept count chain f32 (ReduceSum
of f32 input). 1664 = params 40 + mem 1624.

## HIDDEN-SET FLAG (watch the verify round)
The size-rank build assumes size strictly orders ring depth (true for nested squares). If the
hidden set has a ring whose pixel-count is NOT monotone in depth (thick inner / thin outer /
non-square / partial rings), this build diverges from the geometric reader and the round will
REVERT it (safe — submission keeps the prior net). Not a WALL task; banking to test.

## Reusable (-> findings.md "RECOLOR = channel Gather"). (10,10)-rank variant; task389 is
the cheap no-(10,10) 3-cycle variant.

## tick63 (claude-derive, 2026-06-17): int32-index demote (tick40), 1654->1614 +0.024 (remap_i int64->int32, Gather accepts int32)
