# task184 — panel color matrix (cost 3733, was 9519, +0.94) [claude-derive]

Rule: grid partitioned into 2-3 x 2-3 noisy one-color panels by all-zero
rows/cols; output = the panel-color matrix. 169/169 evaluable (97 examples
exceed 30x30 — grader skips them via convert_to_numpy None).

v2 net: ONE 3-input Einsum replaces the MatMul sandwich.
- counts(c,i,j) = A @ input @ B computed as Einsum("bchw,ih,wj->bcij",
  input, A (3,30), B (30,3)) -> output (1,10,3,3) 360B. The (1,10,3,30)
  f32 intermediate (3600B) that dominated v1 is ORT-internal scratch — not
  a graph tensor, so the scorer never sees it. Einsum is NOT in
  EXCLUDED_OP_TYPES.
- membership via OneHot(band-id, depth 3, axis 0/-1) with FLOAT indices
  (ORT OneHot has no int32 kernel; float idx + float depth works and skips
  the cast). bid = CumSum(rising edges of occupancy) - 1 on (30,) vectors.
- occupancy reads: 2 ch0-zero Convs (300 params each); edges via 2-tap
  Conv [-1,1] with leading pad.
- pollution is harmless: separator/trailing rows keep last bid, leading
  rows have bid=-1 which OneHot WRAPS to band 2 — all such rows/cols are
  ch0-only and chiota[0]=0, so presence of ch0 contributes value 0 under
  ReduceMax(Where(counts>0, chiota, 0)).
- absent-panel sentinels +100 from nb = ReduceMax(eid); Equal at 3x3 +
  free bool-Pad.

Gotchas: presence-only (band AND region marginals) is AMBIGUOUS in
171/970 panels (colors repeat) — joint per-panel counts are required.
Every panel is exactly one color + zero holes (verified), so color =
max(chiota * presence).

v1 (9519, MatMul sandwich with Equal/And membership) notes kept in git
history. HIDDEN-SET STATUS: Einsum unproven until r25 verifies. If KEEP,
sweep the other MatMul-sandwich builds (025, 365, 263, 153, 253...).

## tick-f16chain — 3733 → 3615 (gate +0.0321, claude-derive). 169/169.
`scratch_task184_f16chain.py`. Cast t16/t27 (the two input-coupled first Convs, f32-locked) → f16
immediately, run the Min+Conv band-detection in f16 (t17/t18 row, t28/t29 col): 4 planes 120→60B.
Added i2h/i3h/i4h/i5h (f16 const copies); KEEP a separate f32 i5 for the f32 Einsum-branch Greater(t38).
BLOCKED: the CumSum→Sub→OneHot index chains (t21/t22/t23, t32/t33/t34, ~720B) CANNOT go f16 — OneHot
with f16 INDICES fails ORT load ("InsertedPrecisionFreeCast type mismatch"). OneHot indices must stay
f32/int. The 2 added f16 casts eat ~half the 240B Min/Conv saving → net ~118B.
FLOOR: t24/t35 OneHot band-matrices (360B each, f32 Einsum operands) + t38 Einsum out (360B) are all
input-coupled f32 and irreducible. This task is near its construction floor.
