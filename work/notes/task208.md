# task208 — complete the u8 value-tail (88044 → 82311, +0.067, r177)

**Same lever as [[task265]]** (auto-u8-converted body, f16 output tail left incomplete). WALL, fixed
21×21, dtype-only, hidden-safe. The net has 15 ConvTranspose + 15 AveragePool (f16-locked); their
results feed Sums/Muls that yield {0,1} masks.

**Probed first (no value_info → exposed tail tensors as outputs and ran all examples):** v433, v434,
v435, v439, v440 are ALL {0,1} on every example (structural worst case v433·v434 ≤ 15·15 = 225 < 256
⇒ u8 hidden-safe with margin). My initial "v435 = product of sums → fractional" worry was WRONG —
always probe before deciding.

**Surgery (opset 11, NO bump — u8 Where/Concat/Cast/Pad all work at 11; Pad already input-form):**
- v435 is dual-use (ReduceSum v436 needs f16 + Where v439 wants u8) ⇒ SPLIT: keep v435 f16, add
  `v435u8 = Cast(v435→u8)` for v439.
- `v438 = Where(v437, 0:u8, v119:u8)`; `v439 = Where(v437, v435u8, v120:u8)`; `v440 = Concat→u8`
  (8820→4410); `output = Pad(v440, pads, 0:u8) → u8`.
- v119 (u8) used directly ⇒ v119_u8tof16 dead ⇒ DCE. **v120_u8tof16 STAYS f16** (3 ReduceSums use it).

**Why only +0.067 (vs t265's +0.13):** the two biggest f16 tail planes (v435, v120_u8tof16, 7938 each)
are LOCKED f16 by ReduceSum (no u8 ReduceSum kernel), so only v439/v440/v438 recover, minus the added
v435u8. The ReduceSum lock caps the value-tail win on Conv/ConvTranspose-cored mask nets. 266/266
exact, gate ready=True.

<!-- team-merge-note -->
## team-merge adoption (2026-06-16): cost 82311→12392 (+1.893 pts)
Adopted byte-exact net from `submission-from-team/` (local train+test+arc-gen exact; opset 13).
- ops: Castx13, Subx13, Mulx12, ReduceSumx10, Addx9, Reshapex9, Andx8, Lessx6, Greaterx5, ReduceMaxx4
- working mem by dtype: f32:8416B, bool:3237B, i64:320B, f16:296B
- dominant tensor: cv [1, 1, 30, 30] f32 (3600B)
- optimization landed on: low-precision f16 planes; works on ~1x1 crop, Pad to 30 (output-free); reduced-channel intermediate C=1; Einsum/Conv value-plane collapse; reduction-based feature extraction
