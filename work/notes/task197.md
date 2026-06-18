# task197 — f16-value-plane u8 one-hot collapse (10088 → 9369)

Net ended: `Equal(value[1,1,15×12] f16, palette[0..9]) → Y[1,10,15×12] bool → Pad → output`.
The fat bool one-hot Y is the costly tail. Collapse (r141, f16-value-plane variant):
`Cast(value → u8) → Pad(→[1,1,30,30], sentinel 100 u8) → Equal(u8 palette[1,10,1,1]) → output (FREE)`.
Removes the [1,10,15×12] bool one-hot; adds valu8 [1,1,15×12] u8 + valp [1,1,30,30] u8 (900B).
save = 9·h·w − 900. Bumped opset → 14 (u8 ops). 266/266 byte-exact.

Per-task: flipped neg1 -1→100.

WHY scan_onehot skipped it originally: the value plane is f16, so the naive collapse keeps the new
plane f16 (1800B ≥ the removed one-hot) → negative. The u8 CAST makes the new plane 900B → positive.
FOOTGUN (281/256/197): ORT Cast(float→u8) SATURATES negatives to 0, colliding with palette color-0
— so the -1 o.o.g. sentinel was flipped to +100 before the cast (byte-exact; Equal(100,palette)=empty).
Hidden-safe: function-preserving dtype/structural replica, same fixed box → same hidden coverage.
Tool: work/collapse_u8.py 197. See work/notes/findings.md (one-hot collapse, f16-value-plane variant).

## tick86 DROP-UNIT-CHANNEL / 2D-tail (claude-derive) — 9189 -> 9001, +0.0207. 267/267.
Net runs entirely in 2D (15,12). Tail was masked(15,12 f16)->Cast->masked_ch(15,12 u8)->Reshape->
valu8(1,1,15,12)->Pad(u_sent=100)->valp(1,1,30,30)->Equal(u_pal (1,10,1,1)). Cast masked straight to
a 2D u8 `mu8`, Pad in 2D (pad2d_197=[0,0,15,18]) -> (30,30), Equal broadcasts (30,30) vs (1,10,1,1)
-> (1,10,30,30). Dropped BOTH masked_ch and valu8, keeping one 180B u8 plane.
