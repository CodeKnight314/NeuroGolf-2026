
## DRY (claude-derive, big-net sweep) — per-channel flood, near algorithm-floor
108864, opset17, 135n (MaxPool 56 + Where 31 + Max 28 + Slice 11), already cropped to 18×18, f16.
Rule is a FILL task but NOT simple border flood-fill: tested 4-conn AND 8-conn flood-from-border →
0/265 each (border cell (0,1) becomes 1, while (0,10) stays 0 — not pure connectivity). Per-color
slices (s_ch0/e_ch0...) ⇒ the [1,10,18,18] one-hot head is INTRINSIC to the per-channel flood (can't
collapse to a value plane without a correct cheaper rule). u8 exhausted (r173 swept work/best). PARK
until the true rule is derived (the cheaper algorithm = single-channel bg flood, but the rule is
gnarlier than fill-holes — likely depends on which color encloses / ray structure).

## r188 F16->U8 DEMOTE — 108967 -> 71059, +0.4275 (claude-derive, BANKED; WALL but safe)
The "u8 exhausted (r173)" verdict was WRONG: r173's sweep never realized that the 28 elementwise
`Max(fill_v,fill_h)` ops (the 4-conn cross-dilation) are the ONLY u8-blocker, and
`Max(a,b) == Where(Greater(a,b),a,b)` BYTE-IDENTICALLY (strict Greater; ties a==b -> branch b==a).
The ENTIRE f16 body is BINARY {0,1} (one-hot slices + is_zero/is_one masks + flood states all built
from Where(cond,ONE16,ZERO16)/MaxPool/Max), so f16->u8 is exact. Pass: f16 inits {HALF16 0.5->0,
ONE16 1, ZERO16 0} -> u8 (floor preserves integer-Greater); Cast to=10 -> to=2; each Max -> Greater
(+1 bool[1,1,18,18] 324B) + Where (u8 out); retype every f16 value_info + output -> u8. 265/265
exact under ORT_DISABLE_ALL. Build: scratch_task243_u8.py (programmatic pass on work/best).
WHY HIDDEN-SAFE ON A WALL TASK: this is NOT a new fit (the reverted blend-ds 67878 was). It is a
function-preserving dtype transform of the VERIFIED 108967 net — identical computed function on all
inputs => hidden-identical (r186 lesson: byte-identical demote is safe even WALL). Banked r188.
LEVER (general, -> findings): a flood/select net dominated by f16 carrying only small ints, whose
SOLE u8-blocker is elementwise Max/Min, is fully u8-demotable via Max->Where(Greater) / Min->Where(Less).
Each Max swap adds one bool plane (half the f16 it frees) so it's still a net win on any sizable body.
Remaining fat: input_crop f32 [1,10,18,18] 12960B (input-reader floor); 28 added Greater bools 9072B.
