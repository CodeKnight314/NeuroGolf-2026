# task002 — fill enclosed zeros with 4 (cost 97293 -> 41848, +0.84)

Rule: 4-conn flood from boundary zeros; unreachable zeros -> 4. Walls always
color 3, grids 6x6..20x20, enclosed regions are big concave blobs (up to 109
cells) — closed-form "surrounded in 4 dirs" heuristic fails (40/268).

Construction (268/268):
- Slice ch3 (walls) and ch0 (zeros) cropped to 20x20, cast f16.
- **Visibility seeding**: seed flood with every zero having a straight
  wall-free line to the boundary — 4 directional running-max MaxPools
  (kernel 20x1 / 1x20 with one-sided pads=19, f16 IS implemented in ORT CPU),
  vis = 1 - Min(4 blocked masks), s0 = Min(vis, pass). Provably leak-free
  (line of zeros to the edge is itself a path). Cuts needed flood depth
  21 -> 8 (data max); 14 steps = 1.75x margin.
- Flood: s' = Min(Conv(s, cross center-1), pass) x14 @ 1600B/step.
- Finish: V = 100 - 97*w - z*(96 + 4*s); Pad(value=100) to 30x30 covers
  off-crop sentinel for free; Equal palette bool output.

Params 48, memory 41800. Flood is still half the cost — further cuts need
either fewer steps (risky) or a cheaper full-run propagation primitive
(segment-max needs CumMax which ONNX lacks; doubling shifts cost more than
they save at this size).

## 2026-06-12 redesign audit — PARKED (weak EV, ~+0.21)
Rule re-verified 268/268: enclosed 0-cells (4-conn flood from border,
3s as walls) -> 4. Pure 4-dir visibility FAILS (40/268) — C-pockets.
Escape-flood seeded at [z AND NOT visible] + border converges in max 8
iterations (measured); each iter = Conv(plus-kernel*0.5, f16) + Mul(zf)
= 1.6K (kernel*0.5 keeps f16 < 65504 for 12 iters; values 0-or->=2.4e-4
so Greater(x,0) is exact; do NOT use Min/Max clamps — local fp16 gap).
Budget: flood 12x1.6K=19.2K + visibility seed ~7.6K + setup ~4.8K +
finish ~2.1K ~= 34K vs current 41.8K -> only +0.21. Not built.
Better ideas needed: crop to 3s-bbox canvas (if <=14, saves ~8K ->
+0.45); or decay-kernel 1-D blocked spreads (reach-7/step, alternating
H/V — algebra in session notes, f16 exactness borderline).

## 2026-06-16 re-audit — FLOORED, all open levers closed (DO NOT re-attempt)
- **crop-to-bbox lever is DEAD (data):** non-zero (color-3) bbox max-dim distribution over
  all 268 ex reaches 20 (60 ex at dim 20, 81/268 walls span the FULL grid). Canvas must stay
  >=20 to be hidden-safe -> the "<=14 => +0.45" precondition is FALSE. No crop saving.
- **u8 dtype lever is a WASH (conservation lemma):** 4-conn 1-cell plus-dilation costs the
  same whether f16-Conv (2 planes x 800B) or u8-MaxPool-decomp / u8-alternating-vh
  (more ops x smaller planes). f16-Conv is already optimal. No u8 win.
- step count (14) can't drop without risking the hidden corner-turn depth; size can't drop
  below 20. Input palette confirmed exactly {0,3}. EV of any redesign <= the parked +0.21.
- VERDICT: at floor. Skip in all future grind ticks unless a closed-form 4-conn
  border-reachability (no per-cell iteration) is discovered — none known.

## 2026-06-16 u8 output-frame demote (-> 41348, r218) [claude-derive]
Output frame Cast-before-Pad (generic_u8frame.py): value plane `t61` (integer, range-probed,
<256) -> Cast u8 -> Pad u8 (1800B->900B) -> Equal(u8 palette) -> output. Byte-exact,
function-preserving (hidden-SAFE even if WALL). Value path ['Conv', 'Min']-locked
(no u8 kernel) -> FLOORED for further dtype at 41348. The value-path lock does NOT block the
frame; a prior value-path DRY audit (if any) is orthogonal.
