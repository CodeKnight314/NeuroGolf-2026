## REFRAME+U8 (lever J+L): 11943->11034, +0.0792. Value-guard blocker was neg1=-1 (Pad cval sentinel -1), a PURE out-of-grid sentinel only Equal'd vs palette -> reframe -1 to +100 (also not-in-palette, byte-identical output) lifts the <0 guard, then f16->u8 demote. DISABLE_ALL exact. Function-preserving twice over (sentinel invisible to output + dtype-only) => hidden-safe. /tmp/reframe_demote.py <N> <old> <sentinel-init>. See findings lever (L) reframe ext.

# task134 — downsample block-glyph to 3x3, render in dot color (NEAR FLOOR @11943)

**Status: rule CRACKED & principled net built (266/266, 11943, ready True), adopted over the prior
automated net (12380, ready False). Only +0.036 — the task was ALREADY golfed to ~12380 in
work/best by automated lanes; the scheduler's "22029" was STALE scoreboard.csv. Near floor (peer
floor ~4368 but that's optimistic for a variable-input reader). Don't expect more here.**

## Rule (VERIFIED 266/266, scratch_task134_downsample3.py)
Two nonzero colors. BLOCK color = dense compact glyph (solid sub-blocks tiling a 3x3 within its
bbox); DOT color = scattered noise. Output (FIXED 3x3) = the block's 3x3 occupancy pattern rendered
in the DOT color. Variable input (~20x20+).
- discriminate via **density2 = count/(distinctRows*distinctCols)** -> block is dense, dot scattered.
  (plain count fails: block is sometimes minority [ex17] sometimes majority [ex0/115]. plain
  position-VARIANCE fails on big glyphs [ex115: 18x18 block has higher var than the few scattered
  dots]. density2 = 266/266 and needs only rowHas/colHas SUMS, no per-channel bbox.)
- block bbox from the SINGLE selected B-plane; bbox is divisible by 3 -> integer thirds -> band
  membership matrices RB(3,30),CB(30,3); on = RB @ B @ CB, threshold >0.
- re-onehot in ONE free Equal: outval = Pad(on*dotcolor, value=-1) (outside-3x3 -> -1 -> no channel;
  inside off-cell -> 0 -> channel0; inside on -> dotcolor). f16 outval.

## Cost floor: B-plane (30x30 f32, einsum from f32 input, ~3600) + rowHas/colHas (2x1200, for
density2) + outval (f16 1800) + band/matmul small. ~12K. B can't go f16 cheaply (einsum follows f32
input dtype; casting names both). Genuinely near floor for a variable-input 30x30 reader.

## META (cost me a pass): the scheduler queue/dossier `cost` comes from scoreboard.csv and is STALE
(pre-automated-golf). The REAL frontier is work/costs.json / work/best/*.onnx. ALWAYS check costs.json
(or `gate.py check`) for the true current cost before estimating EV — a "22029" task may already be
12380 in work/best (adopted but unbanked because the automated pass recorded dry). Cross-ref BOTH:
scoreboard for the original-net cost, costs.json for what's already been golfed.

<!-- team-merge-note -->
## team-merge adoption (2026-06-16): cost 11034→8839 (+0.222 pts)
Adopted byte-exact net from `submission-from-team/` (local train+test+arc-gen exact; opset 17).
- ops: Reshapex6, Subx6, Gatherx6, ArgMaxx5, Castx4, Mulx4, Addx4, ReduceMaxx3, Slicex2, Andx2
- working mem by dtype: f32:6396B, u8:1538B, i64:800B, bool:60B
- dominant tensor: block_mask_f32 [1, 1, 30, 30] f32 (3600B)
- optimization landed on: low-precision u8 planes; works on ~1x1 crop, Pad to 30 (output-free); reduced-channel intermediate C=1; reduction-based feature extraction
