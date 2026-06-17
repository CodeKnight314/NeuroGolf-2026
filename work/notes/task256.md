# task256 — f16-value-plane u8 one-hot collapse (7087 → 6467)

Net ended: `Equal(value[1,1,13×13] f16, palette[0..9]) → Y[1,10,13×13] bool → Pad → output`.
The fat bool one-hot Y is the costly tail. Collapse (r141, f16-value-plane variant):
`Cast(value → u8) → Pad(→[1,1,30,30], sentinel 100 u8) → Equal(u8 palette[1,10,1,1]) → output (FREE)`.
Removes the [1,10,13×13] bool one-hot; adds valu8 [1,1,13×13] u8 + valp [1,1,30,30] u8 (900B).
save = 9·h·w − 900. Bumped opset → 14 (u8 ops). 266/266 byte-exact.

Per-task: flipped neg1 -1→100.

WHY scan_onehot skipped it originally: the value plane is f16, so the naive collapse keeps the new
plane f16 (1800B ≥ the removed one-hot) → negative. The u8 CAST makes the new plane 900B → positive.
FOOTGUN (281/256/197): ORT Cast(float→u8) SATURATES negatives to 0, colliding with palette color-0
— so the -1 o.o.g. sentinel was flipped to +100 before the cast (byte-exact; Equal(100,palette)=empty).
Hidden-safe: function-preserving dtype/structural replica, same fixed box → same hidden coverage.
Tool: work/collapse_u8.py 256. See work/notes/findings.md (one-hot collapse, f16-value-plane variant).

<!-- claude-derive 2026-06-16 -->
## fp16 demote (2026-06-16): via demote_v2.py
Mechanical f32→f16 demote with pinned-f32 island (couplers reading input + no-f16-kernel ops),
boundary casts auto-inserted; byte-exact under scorer DISABLE_ALL.
