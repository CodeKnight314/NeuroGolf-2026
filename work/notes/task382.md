# task382 — falling pattern with marker shifts (cost 67838 -> 25654, +0.97)

Rule: 8-pattern on one edge (top/bottom row OR left/right col) falls across
the grid; each 2-marker on the perpendicular opposite edge shifts it one
step cumulatively (direction away from the marker side, accumulating from
the pattern edge outward). Markers stay. Verified 266/266; <= 20x20.
Classification gotcha: marker side decides orientation — rowcase iff all
markers share col 0 or W-1 (single corner markers never ambiguous in data).

Construction: conditional Transpose+Where (f16 Where) normalizes everything
to "row pattern, vertical fall"; pattern row at 0 OR H-1 selected by
Gather(prow = (1-top)*(H-1)); shift vector = Where(top, CumSum,
reverse-CumSum) of marker-row flags (CumSum reverse attr); per-row shift
applied as Gather(P0vec (20,), int32 clamp(ciota - dir*s) plane) — a (20,)
data + (1,1,20,20) index Gather broadcasts the whole shifted fall in one op;
bounds mask kills clamp spill; Max overlays the 2s; conditional Transpose
back. Equal at 20x20; bool-Pad free output. Params 87, memory 25567.

## u8 ONE-HOT-OUTPUT COLLAPSE — 25654 → 22955 (+0.1112, claude-derive, r153). 266/266.
`scratch_task382_u8.py`. The value plane t95 is f16-LOCKED (Max t85 upstream, no u8 kernel), range
0..208 (in-grid colors 0..9 + sentinels ≥10). Tail was a fat one-hot: t96=Equal(t95,i19=[0..9]) →
bool [1,10,20,20]=4000B → Pad→output. COLLAPSE: t95u=Cast(t95→u8) → t95p=Pad(t95u,i18,**sent=99**)
[1,1,30,30] u8 900B → output=Equal(t95p,i19_u8). i19 INCLUDES 0 (real color) ⇒ pad MUST use a ≥10
sentinel (99), not 0. Net −2700B (drop 4000, add 400+900). Hidden-safe: identical per-cell one-hot;
pad + in-grid ≥10 sentinels both miss [0..9]. Rest of net (Max/CumSum/ArgMax-cored) stays f16.
