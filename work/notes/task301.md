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
