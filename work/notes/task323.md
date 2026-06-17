# task323 — bool-Concat-mask one-hot collapse (4532 → 4093, +0.1019)

## Rule (unchanged from the banked net)
Fixed 13×13 output, palette {0,5,8}. The banked net builds three per-channel bool masks:
- channel 8 = `out8_b` = input channel-8 (color-8 cells pass through),
- channel 5 = `out5_b` = a Conv-stamp of color-8 (color-8 neighborhood → recolor 5),
- channel 0 = `out0_b` = background = `Not(out5_b OR out8_b)`,
- all other channels = `zero_b` (always-false constants).

`out13_b[1,10,13,13] bool = Concat(out0_b, zero, …, out5_b, …, out8_b, …)` → `Pad` → `output`.

## The collapse (r141 one-hot OUTPUT collapse, Concat-mask sub-variant)
The fat `[1,10,13,13]` bool one-hot is the costly tail. Collapse to a single u8 value plane:
- `value_u8 = 5·out5_b + 8·out8_b` (u8), in {0,5,8} — because **out5_b ∩ out8_b = ∅** (net
  validity: a cell is color-5 OR color-8, never both) and the output is **always 13×13 fixed**
  (no all-off rows), every cell is exactly one of {0,5,8}. Background 0 falls out for free
  (both masks 0 → value 0), so `out0_b` and the `zero_b`/`nonzero_b` chains become dead and are
  reachability-pruned from `output`.
- `Pad(value → [1,1,30,30], sentinel=100)` — 100 ∉ palette[0..9].
- `Equal(value_padded, palette[1,10,1,1])` → `output` (FREE).

Removes the `[1,10,13,13]` bool one-hot (1690B) + dead mask chains; adds a `[1,1,13,13]` u8 value
plane + a `[1,1,30,30]` u8 pad (900B). Net −439B → 4093.

## opset bump 13 → 14 (grader-accepted)
u8 `Mul`/`Add` need **opset ≥ 14** (the banked net was opset 13). The builder bumps every
`""`/`ai.onnx` opset_import < 14 up to 14. Opset 14 is probe-verified grader-accepted.

## Byte-exactness & hidden-safety
- 172/172 byte-exact over train+test+arc-gen (first try).
- The pad BAND changes only in representation: `Equal(100, palette)` = all-false = empty, which is
  IDENTICAL to the old bool-Pad value 0. The in-box 13×13 region re-one-hots to exactly the same
  colors. Box size unchanged (13×13) → **same hidden coverage as the original**. This is a
  function-preserving replica, so the WALL/overfit caveat does not apply (the function on every
  possible input is identical to the banked net).

## Builder
`scratch_task323_collapse.py` — loads `work/best/task323.onnx`, bumps opset, splices the u8
value-plane chain, reachability-prunes dead nodes from `output`, rebuilds value_info + initializers.
Adopted via gate (cheaper + byte-exact), persisted to `solved_onnx/task323.onnx`.

<!-- team-merge-note -->
## team-merge adoption (2026-06-16): cost 4093→3754 (+0.086 pts)
Adopted byte-exact net from `submission-from-team/` (local train+test+arc-gen exact; opset 18).
- ops: Castx3, Wherex3, Slicex1, QLinearConvx1, Orx1, Addx1, Padx1, BitwiseAndx1
- working mem by dtype: u8:1914B, f32:676B, bool:507B
- dominant tensor: code30 [1, 1, 30, 30] u8 (900B)
- optimization landed on: low-precision u8 planes; works on ~13x13 crop, Pad to 30 (output-free); reduced-channel intermediate C=1
