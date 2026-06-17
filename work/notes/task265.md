# task265 — complete the u8 value-tail on an auto-converted net (39162 → 34311, +0.13, r177)

**Rule (preserved byte-identically; WALL, dtype-only golf).** Fixed 18×18 grid. A ConvTranspose +
squared-distance detector (`Less(d²,1e-4)`, fractional → f16-locked) produces a recolor mask; the
output one-hot uses only colors 0/2/5 (the other 7 channels are a reused zero plane `v43=Mul(v16,0)`).

**Lever — finish a half-done u8 conversion.** The net's tensor names (`_fp16_input`,
`v16_u8_back_to_fp16`, `v26_u8_back_to_fp16`) show an automated u8 pass converted the BODY to u8 but
left the OUTPUT TAIL f16: the auto-converter stops at the `Sub` (v42 can be −1) and at the f16
ConvTranspose branch. The f16 fractional island (v27..v35) ends in **bools** (v24/v31/v35) — keep it
f16. Everything assembling the output one-hot is integer/{0,1}/{−1,0,1}, so it completes to u8:
- `v41 = Cast(v41_where_and: bool → u8)` (was → f16)
- v16/v17 are ALREADY u8 → use directly (drop their `_u8_back_to_fp16` casts; **v16's cast survives —
  an earlier Conv still reads it**, so use DCE, don't blind-drop)
- `v42 = Sub(v16:u8, v41:u8)` — u8 Sub **saturates** 0−1→0; f16 gave −1; both `>0`==False ⇒ exact
- `v43 = Mul(v16:u8, 0:u8)`; `v44 = Concat(...) → u8 [1,10,18,18]` (6480→3240); `Pad → u8 output`

**opset 10 → 14 required:** u8 Add/Sub/Mul need opset≥14; opset-10 Pad is float-only + attr-form →
rewrite as opset≥11 **input-form** Pad (pads/constant_value as inputs), which is u8-capable. ir_version 7.

**Hidden-safety (WALL).** Pure dtype change on planes that feed ONLY the grader's `>0` threshold; u8
saturation preserves `>0` for EVERY input, so the computed function is byte-identical (rule untouched).
266/266 local exact, gate ready=True, gain +0.1323.

**General lesson — a fresh systematic vein.** The r173 fleet u8 sweep auto-converted net BODIES but
frequently left the OUTPUT Concat/Pad f16 (the auto-tool is conservative around Sub-producing-negatives
and float-locked Conv/ConvTranspose branches). **Scan work/best for nets with `_u8_back_to_fp16` /
`_fp16_input` names whose output-writer chain is still f16/f32, and hand-complete the u8 tail** (the
−1→0 saturation insight + opset 10→14 Pad rewrite are the enablers). See [[neurogolf-state-2026-06-10]].

<!-- team-merge-note -->
## team-merge adoption (2026-06-16): cost 34311→11950 (+1.055 pts)
Adopted byte-exact net from `submission-from-team/` (local train+test+arc-gen exact; opset 13).
- ops: Castx3, Greaterx3, Wherex3, Slicex2, AveragePoolx1, MaxPoolx1, Concatx1, Convx1, ReduceMaxx1, Lessx1
- working mem by dtype: f16:5114B, f32:2592B, u8:2485B, bool:1620B
- dominant tensor: zf32 [1, 1, 18, 18] f32 (1296B)
- optimization landed on: low-precision f16 planes; works on ~17x17 crop, Pad to 30 (output-free); reduced-channel intermediate C=1; Einsum/Conv value-plane collapse; reduction-based feature extraction
