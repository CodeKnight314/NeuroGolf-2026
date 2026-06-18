# task021 — 15x15 -> 2x4 bbox crop (cost 3797, FLOORED on f32-input-reader)

## tick44 floor-audit (claude-derive 2026-06-17) — DRY, do not re-pass for dtype/crop
Breakdown: params 71 + mem 3726. DOMINATED by two f32 input-reader reductions:
- safe_name_6 = ReduceSum(input, axis=W) [1,10,30,1] f32 = 1200B (per-(color,row) count)
- safe_name_7 = ReduceSum(input, axis=H) [1,10,1,30] f32 = 1200B (per-(color,col) count)
Both are the f32-INPUT-COUPLING floor: ReduceSum/ReduceMax of the f32 one-hot input is f32
(output dtype = input dtype). Can't demote — the only way to a cheap-dtype profile is
Greater(input,0.5)->bool [1,10,30,30]=9000B FIRST (then reduce), which is 4x worse than the
2400B it would replace, and bool-reduce is unsupported locally anyway. Rest (And bool
[1,10,30,1]=300 + i32 coord casts + LessOrEqual bools) is minimal. FLOORED ~2700 hard.
Same family floor as t174/t308 (per memory tick41/tick44). Reopen only with a genuinely
cheaper detection rule (e.g. if presence can be derived without per-color full-res profiles).
