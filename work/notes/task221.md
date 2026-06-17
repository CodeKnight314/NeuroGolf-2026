# task221 — raster tiling by zero count (cost 2830, was 43407, +2.73)

Rule: 3x3 input; B = number of ZERO cells; output (3B)x(3B); the input patch
is stamped into the first 9-B block positions in raster order; remaining
blocks are 0 (ch0=1 inside the output region). Verified 267/267.

Construction (fp16, params 122, memory 2708):
- B = ch0 entry of the free counts reduce. count = 9-B.
- Stamp driver (1,1,10,10) = Less(bi*B + bj, count) & (bi<B) & (bj<B), built
  entirely from broadcast arithmetic on iota inits (raster order is AFFINE in
  block coords — no LUT needed).
- ch0 driver = region & ~stampmask. Two-driver ConvTranspose (task315
  pattern): X=(1,2,10,10), W=Concat(patch, ch0-ones)=(2,10,3,3), strides 3 ->
  (1,10,30,30) f16 "output" free.

## r160 (claude-derive) f32->f16 value-chain golf 2830 -> 2626 (+0.075), 267/267 exact, gated+adopted
t11=ReduceSum(input) (input-coupling, tiny 40B) -> t12=Slice -> arith t13=Sub(i4,t12)/t14=Mul(i5,t12)/
t15=Add(t14,i6) -> Less masks (bool) -> Cast(f16) -> Concat -> ConvTranspose. Big f32 = t15 [1,1,10,10]
400B. RECOVER: cast t11->t11_h f16 (+20B, rewire t12 Slice); retype i4/i5/i6->f16 (dual-use in BOTH
the arith AND the Less masks -> all-f16, no split). F16_VI t12/t13/t14/t15. All vals int<=72 f16-exact;
Less exact. Replica (dtype-only, byte-exact) -> hidden safe.

## r201 DRY — dtype lever FLOORED (audited dump, ~+0.04 only, not worth a slot) [claude-derive]
Re-dumped at 2626. The big planes are all FLOORED for cheap levers:
- t25 [1,2,10,10] 400B + t28 [2,10,3,3] 360B + t27 [1,10,3,3] 180B = ConvTranspose input/weight,
  must be FLOAT (no u8 ConvTranspose kernel) -> can't u8.
- t26 [1,10,3,3] 360B f32 = the input-slice patch (Slice of the f32 `input` -> forced f32; its
  f16 cast t27 already exists downstream).
- t11 [1,10,1,1] 40B f32 = ReduceSum(input) input-reader (already cast to t11_h f16).
The ONLY u8-able plane is the raster-index arith t15 [1,1,10,10] 200B->100B (ints <=90, non-neg):
chain t12->t13(Sub,non-neg 9-count)->t14(Mul)->t15(Add)->t16(Less) all u8-OK @opset14, masks bool.
Saves ~110B total -> +0.043, BELOW the 0.05 dry threshold. Not worth a build/bank slot. If ever
batched with another win for free, the t15-chain u8 demote is the move. Otherwise FLOORED.

<!-- team-merge-note -->
## team-merge adoption (2026-06-16): cost 2626→2325 (+0.122 pts)
Adopted byte-exact net from `submission-from-team/` (local train+test+arc-gen exact; opset 9).
- ops: Lessx4, Concatx3, Andx3, Castx2, ReduceSumx2, Subx2, Slicex1, Greaterx1, Wherex1, Mulx1
- working mem by dtype: f16:1364B, bool:523B, f32:324B
- dominant tensor: sel [1, 2, 10, 10] f16 (400B)
- optimization landed on: low-precision f16 planes; works on ~3x3 crop, Pad to 30 (output-free); reduced-channel intermediate C=2; reduction-based feature extraction
