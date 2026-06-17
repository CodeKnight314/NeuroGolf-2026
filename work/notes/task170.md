# task170 — f32→f16 whole-net golf (WALL task, byte-exact dtype replica)

**Rule:** 675-node template/distance-matching net (Conv 3×3/4×4/5×5 block detectors +
squared-distance placement). UNTOUCHED — this is a dtype-only replica.

**Cost:** 61055 → **41327** (+0.39, r-pending). params 252, mem 60803→41075.

## Why it's f16-safe (whole net)
- **NO F16_BLOCK ops** (no Div/Sqrt/Pow/Exp/Log/Floor/Ceil/Round/CumSum).
- Every tensor f16-safe: almost all {0,1}/small ints ≤2048 (f16-EXACT). The only >2048
  tensors are 5 squared-distance planes (v501/v667=33489=183², v965/v584/v826) that feed
  **only** `Less(·, v0)` with **v0=1e-4** — a "d²==0" test. f16 rounds nonzero squares to
  ≥1 (never <1e-4) and 0 stays exact ⇒ byte-exact.
- All other comparisons are decision boundaries among f16-exact small ints: counts vs 0.5,
  Conv-window counts vs 8.5/15.5/24.5 (==9/==16/==25 full-block tests).
- ArgMax (10) / ReduceMax (10) / ReduceSum (7) inputs are all f16-exact ⇒ identical results.

## The cut (input-coupling head stays f32)
- **HEAD f32 (8200B):** the 27 direct input-readers — v216=Gather(input), v217=
  ReduceSum(input), v132..v156 = 25 Slice(input) — PLUS v218=Sub(v217,v216) (both head).
  Slice/Gather/ReduceSum of the f32 `input` must output f32 (input is contract-fixed-FREE).
- **BODY → f16 (47656→23828B):** everything else.
- **Bridges:** one `Cast(→f16)` per HEAD tensor feeding a BODY node (deduped). v216/v217
  feed only v218 → no bridge; v218_h unlocks the whole main body; each slice feeding body
  gets a tiny 20B bridge.
- All float initializers → f16. **Cast-flip:** every Cast with `to=FLOAT` producing a body
  tensor flipped `to=FLOAT16` (32 Casts, mostly Cast(bool→f32) {0,1} masks).
- output declared f16 (FREE; grader threshold >0 works on f16).

## Hidden-set safety
Byte-exact dtype replica — the function is IDENTICAL on every input (only storage dtype
changed), so the WALL/overfit risk (local-fit ≠ hidden) does NOT apply; f16-exactness
proven structurally above. 266/266 local byte-exact.

## Reusable: this is the GENERIC whole-net f16 converter
`scratch_task170_f16.py` auto-detects input-readers (→HEAD f32), auto-flips body Casts
to=1→10, auto-bridges HEAD→BODY edges, casts all float inits f16. Applies to ANY net with
**no F16_BLOCK ops + all ranges f16-safe** (range_probe to confirm). The input-coupling
head is the only f32 residue; EV ≈ (BODY−HEAD)/2.

<!-- team-merge-note -->
## team-merge adoption (2026-06-16): cost 41327→38952 (+0.059 pts)
Adopted byte-exact net from `submission-from-team/` (local train+test+arc-gen exact; opset 17).
- ops: Addx10, Wherex10, Andx8, ReduceMaxx8, Slicex7, Castx6, Greaterx6, Subx6, ReduceMinx4, Mulx4
- working mem by dtype: i32:21860B, bool:9516B, u8:3720B, f32:3676B, i64:16B
- dominant tensor: II [32, 32] i32 (4096B)
- optimization landed on: low-precision u8 planes; works on ~4x4 crop, Pad to 30 (output-free); Einsum/Conv value-plane collapse; CumSum prefix trick; reduction-based feature extraction

## int32 VALUE-PLANE -> uint8 (2026-06-17, claude-derive): 38952 -> 35650 (+0.089). 266/266.
`scratch_task170_idxu8.py`. `idx_i32 = Cast(idx_f)` was a [1,1,30,30] **int32** color
plane (3600B) consumed ONLY by `Greater(>0)`, `Equal(==gdom)`, and `Gather` as DATA —
none need int32. Flipped that Cast (and `Cast->gdom_i32`) `to=UINT8`; the forward chain
`pal_rows->pal4d->palette->lab_in->label->lab4` (all <=99) propagates uint8 -> idx_i32
3600->900B. Island-only consts `zero_i32`,`levels` retyped in place; **cloned** `_pos99_u8`
for the island `Where(...lab_in,_pos99)->label` since `_pos99` is SHARED with 4 coordinate
Wheres (int32 `_coord`, must stay int32). FLOORED: CumSum chain `dm_i32/cs0/cs/II` (21860B
int32) can't demote — CumSum has no u8/i8/i16 type support and no local f16 kernel.
