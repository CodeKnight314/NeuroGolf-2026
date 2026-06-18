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

## tick82 — FLOOR ANALYSIS (dry). 77-node path/spiral in_place net, cost 22955. ~14 (1,1,20,20)
f16 800B planes (t74-t95) are the bulk (~11K). The value chain is FLOAT-LOCKED: t85=Max(t83,t84)
(u8 Max unimplemented locally -> can't demote/verify), and signed coordinate intermediates (t72,t73,t74
= t73-arange go negative) need f16. Final t95->t95u u8->Pad(sent 99)->Equal already collapses the tail.
Not cleanly u8-demotable; algorithm-floored.

## Pass (claude-derive): 22955 -> 22076 (+0.039), 266/266
tick91 reach-mask->bool fold x3: dropped t78 (Cast(t77 bool)->f16, 800B, only consumer
t83=Mul) -> t83=Where(t77,t82,0); same for t89/t90 and t92/t93 (40B each, i15=100 reused
as the "on" value). All f16, exact. Build: scratch_task382_maskfold.py.

## REMAINING HEADROOM (deferred — bigger but risky, ~+0.15 if it lands)
The f16 value-plane TAIL (t43,t44,t81,t82,t83,t84,t85,t86,t87,t94,t95; mostly 800B @20x20)
holds small non-neg integers (colors<=10, products<=80, +0/100 markers; final t95 already
casts to u8 so runtime values fit u8). Cascade-demote to u8 (halves each 800->400B):
  - t85=Max(t83,t84) f16 -> u8 via tick92 Where(Greater(t83,t84),t83,t84)
  - t95u=Cast(t95 f16->u8) becomes identity -> DROP, feed t95(u8) straight to Pad.
BLOCKERS to verify first: (1) t23->u8 would force t30=ReduceMax(t23)->u8 then ArgMax(u8) —
ORT u8 ArgMax support UNVERIFIED (bool ArgMax is known to FAIL). (2) t74=Sub(i8,t73) may go
negative before Clip — u8 underflow. (3) CumSum path (t61=Cast f16->f32) stays f32. So the
clean cut is t43/t44 DOWN to t95 EXCEPT the ArgMax(t30) and CumSum branches. Trace dtype-joins
carefully; gate incrementally.
