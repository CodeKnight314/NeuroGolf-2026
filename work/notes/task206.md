# task206 — f16-value-plane u8 one-hot collapse (7740 → 7345)

Net ended: `Equal(value[1,1,12×12] f16, palette[0..9]) → Y[1,10,12×12] bool → Pad → output`.
The fat bool one-hot Y is the costly tail. Collapse (r141, f16-value-plane variant):
`Cast(value → u8) → Pad(→[1,1,30,30], sentinel 100 u8) → Equal(u8 palette[1,10,1,1]) → output (FREE)`.
Removes the [1,10,12×12] bool one-hot; adds valu8 [1,1,12×12] u8 + valp [1,1,30,30] u8 (900B).
save = 9·h·w − 900. Bumped opset → 14 (u8 ops). 266/266 byte-exact.

Per-task: no negative sentinel; value plane via Max/Add chain, all nonneg.

WHY scan_onehot skipped it originally: the value plane is f16, so the naive collapse keeps the new
plane f16 (1800B ≥ the removed one-hot) → negative. The u8 CAST makes the new plane 900B → positive.
FOOTGUN (281/256/197): ORT Cast(float→u8) SATURATES negatives to 0, colliding with palette color-0
— so the -1 o.o.g. sentinel was flipped to +100 before the cast (byte-exact; Equal(100,palette)=empty).
Hidden-safe: function-preserving dtype/structural replica, same fixed box → same hidden coverage.
Tool: work/collapse_u8.py 206. See work/notes/findings.md (one-hot collapse, f16-value-plane variant).

## r201 — MORPHOLOGY f16->u8 demote (lever M, 7345 -> 6679, +0.0951, claude-derive)
266/266 byte-exact (`/tmp/vdemote.py 206 7345` -> /tmp/ng/task206_u8.onnx). The prior pass
only u8'd the FINAL tail; the ~12 mid-net [1,1,12,12] f16 value planes (t23/t26/t27/t62..t66/
t79/t80, all nonneg ints in [0,200]) were still f16. vdemote demoted 32/36 f16 inters to u8,
Max(t27,t65)->Where(Greater,...), boundary casts auto. Underflow-safe: t27=Sub(t23,t26) never
negative (t26=5 only where t23=5=the marker). i11=0.5 Greater-threshold -> u8 0 (integer t27).
RESIDUAL HEADROOM (~+0.075, untaken): vdemote keeps t25/t35 f16 because its ISLAND set wrongly
lists ReduceMax (which HAS a u8 kernel, exact on ints). The true blocker is only ArgMax (no u8
kernel). A hand-build could: t25/t35->u8, ReduceMax(u8)->u8, Cast(reduce-vec->f16) before each
ArgMax (4 tiny [1,1,12,1] casts) -> ~6199, +0.17 total. vdemote2 (ReduceMax out of ISLAND +
ArgMax in) FAILS: the tool assumes island ops have FLOAT outputs and adds an "_od" float cast on
ArgMax's int64 output (type clash). Fixing vdemote's int-output island handling would unlock this
class generally (any ReduceMax->ArgMax value net). The two f32 input-readers t22 (Einsum value
plane)+t24 (Slice ch5) = 1152B stay (input-coupling floor).

## r-pending WIN -- fuse redundant bool->u8->f16 Cast chains: 6679->6535 [claude-derive]
`work/fuse_cast_chains.py 206`. Dropped pointless interior u8 cast(s) wedged before an f16 cast (ng_c_*/_v_*). bool->u8->f16 == bool->f16 byte-identically => hidden-safe. See findings tick 7.
