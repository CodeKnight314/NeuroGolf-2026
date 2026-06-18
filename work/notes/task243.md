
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

## tick44 ⭐ U8-MAX REVERT — 71059 -> 61987 (+0.1366), VERIFIED but PENDING KAGGLE (claude-derive 2026-06-17)
The r188 demote replaced 28 elementwise `Max(a,b)` (4-conn cross-dilation combine) with
`Where(Greater(a,b),a,b)` SOLELY to make the net load in local ORT (which lacks a uint8 Max
kernel). Each swap costs one extra bool `[1,1,18,18]` plane (324B) = **9072B of pure
local-gateability tax**. On KAGGLE uint8 Max IS implemented (canon norm) -> revert all 28 to a
single `Max` each, dropping the 28 Greater bool planes. 265/265 byte-exact (Max(a,b) ==
Where(Greater(a,b),a,b) for u8, strict-Greater ties resolve to b==a). Static cost 61987 (params
103 + mem 61884); tight value_info so static==true Kaggle cost.
- WHY HIDDEN-SAFE ON WALL: identical computed function on all inputs => hidden-identical to the
  verified 71059 net (same r186/r188 logic). No new fit.
- CAN'T be gate.py-adopted: uint8 Max -> NOT_IMPLEMENTED in local ORT 1.23.2 -> won't load ->
  scorer/gate refuse. Verify byte-exactness via the int32 shim (Cast u8->i32 around each Max,
  run, Cast back) — does NOT change submitted bytes/cost. Builder + shim:
  `work/pending_kaggle/build_task243_u8max.py`; submitted net
  `work/pending_kaggle/task243_u8max.onnx` (md5 b09081deb858fd15f71de75e8bf535e1, 16387B).
- STATUS: user chose "persist, don't submit yet" (2026-06-17). To bank: drop into a Kaggle
  verify round (it's a canon-style uint8 net). NOT in work/best (would break local gate).
- GENERIC LEVER: any locally-gated net that demoted `Max->Where(Greater)` / `Min->Where(Less)`
  to dodge the missing uint8 Max/Min kernel carries one wasted bool plane per swap. Reverting to
  the real u8 Max/Min on a Kaggle-bound net recovers them. Repo scan (/tmp/scan_maxwhere.py):
  t243 dominates (28 swaps, 9072B); only crumbs elsewhere (t161 509B, t169 300B).
