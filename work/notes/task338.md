# task338 — fill hollow rectangles (cost 23433, was 45016, +0.65) [claude-derive]

Rule: hollow rectangles outlined in 2 on an NxN grid (N in [10,25], square);
output = ring erased, interior filled with 3; solid blocks vanish. 267/267.

GOTCHA: the naive "0-cell with a 2 in all 4 directions" test fails on 10
arc-gen examples — corridor cells between separate rectangles see 2s in all
four directions. True enclosure needed.

Two exact designs tested in numpy (both 267/267):
- visibility-seeded flood: works, max 3 steps, but ~32K (4 vis MaxPools +
  per-step MaxPool+Mul at 25x25 f16) + hidden-set step-depth risk.
- ADOPTED corner-prefix (no iteration, no depth risk): rings are axis-aligned
  so interior = 2-D prefix sum of the +/- stab plane.
  - Conv (1->4, 3x3, bias -2) + Relu = the four ring-corner indicators;
    each 2x2 corner test (3 ring cells + diag 0; ==3 after sum, Relu(x-2)
    gives exact 0/1) is PRE-SHIFTED inside its 3x3 kernel so channel k's
    output already sits at the interior-bbox corner -> combine Conv is 1x1
    with weights [+3,-3,-3,+3]. Solid blocks self-exclude (diag=1 -> sum 2).
  - 2-D prefix sums = two f16 MatMuls with tril/triu ones (625 params each)
    — replaces f32 CumSum + two casts.
  - V = cum (0/3) + 100 sentinels; Pad(value=100) f16 to 30x30; free Equal
    with pal junk values 20x for unused channels.

## r201 DRY (claude-derive) — f16 island-LOCKED, do not re-attempt dtype/vdemote
vdemote (lever M) BACKFIRES: -0.325 (23433->32432). The f16 mass (19502B) is Conv(1->4)+Relu
t16/t17 [1,4,25,25] 10000B + two prefix-sum MatMuls t18/19/20/30/31 [25,25] — all no-u8-kernel
ISLANDS, so demoting the rest just adds boundary casts. Corner-prefix design is already tight
(pre-shifted 3x3 kernel, 1x1 [+3,-3,-3,+3] combine, tril/triu MatMul prefix sums). No structural
fold: t16(Conv-out) feeds Relu->t17 feeds 1x1 Conv, both island-locked; 4 channels are 4 distinct
corner patterns (can't merge pre-Relu). Var-grid N in[10,25] -> crop-front hidden-risky + the
25x25 tril/triu matrices are fixed-size (no dynamic crop). FLOOR. Next: algorithm change only.

## 2026-06-16 u8 output-frame demote (-> 23158, r218) [claude-derive]
Output frame Cast-before-Pad (generic_u8frame.py): value plane `t31` (integer, range-probed,
<256) -> Cast u8 -> Pad u8 (1800B->900B) -> Equal(u8 palette) -> output. Byte-exact,
function-preserving (hidden-SAFE even if WALL). Value path ['Conv', 'MatMul', 'ReduceSum']-locked
(no u8 kernel) -> FLOORED for further dtype at 23158. The value-path lock does NOT block the
frame; a prior value-path DRY audit (if any) is orthogonal.
