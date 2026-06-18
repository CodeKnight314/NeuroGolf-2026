# task301 — f16-value-plane u8 one-hot collapse (6721 → 6326)

Net ended: `Equal(value[1,1,12×12] f16, palette[0..9]) → Y[1,10,12×12] bool → Pad → output`.
The fat bool one-hot Y is the costly tail. Collapse (r141, f16-value-plane variant):
`Cast(value → u8) → Pad(→[1,1,30,30], sentinel 100 u8) → Equal(u8 palette[1,10,1,1]) → output (FREE)`.
Removes the [1,10,12×12] bool one-hot; adds valu8 [1,1,12×12] u8 + valp [1,1,30,30] u8 (900B).
save = 9·h·w − 900. Bumped opset → 14 (u8 ops). 266/266 byte-exact.

Per-task: no negative sentinel; value plane via MatMul/Add chain, all nonneg.

WHY scan_onehot skipped it originally: the value plane is f16, so the naive collapse keeps the new
plane f16 (1800B ≥ the removed one-hot) → negative. The u8 CAST makes the new plane 900B → positive.
FOOTGUN (281/256/197): ORT Cast(float→u8) SATURATES negatives to 0, colliding with palette color-0
— so the -1 o.o.g. sentinel was flipped to +100 before the cast (byte-exact; Equal(100,palette)=empty).
Hidden-safe: function-preserving dtype/structural replica, same fixed box → same hidden coverage.
Tool: work/collapse_u8.py 301. See work/notes/findings.md (one-hot collapse, f16-value-plane variant).

## U8-DEMOTE of value plane t16 (claude-derive) — 6326 -> 6194, +0.0211. 266/266.
t16=Cast(t15 f32 reader -> f16) value plane (color+1) used ONLY by Greater(t16,0.5) + ReduceMax(t16).
Demoted to u8: Greater(t16 u8, 0) [u8 Greater WORKS locally; threshold 0 == >0.5 for ints], ReduceMax
u8 -> t20u then Cast->f16 (downstream Mul/MatMul need float). -132B. The other f16 planes
(t18/t27/t39/t42/t43/t44/t51/t52) all feed ReduceSum or MatMul = u8-unsafe -> f16-floored.
FOOTGUN HIT: first attempt 0/266 because I hand-rebuilt the ReduceMax node WITHOUT its axes=[3]/
keepdims=1 attrs (reduced to scalar). Fix: CopyFrom the original node, only swap output name.
