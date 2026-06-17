# task020 — diamond symmetry completion (cost 28998 -> 12508, +0.84)

Rule: 13-cell 4-fold pattern (center / 4-diag ring / 4 edge-mids / 4 corners,
one color per class, >=1 cell of each class present); output = the completed
pattern. 10x10 grids, center in rows/cols 3-6. Verified 266/266.

Construction (first-try ORT match):
- Center: fit = Conv(occ, 13-cell template (1,1,5,5), pads 2); center mask =
  Equal(fit, ReduceSum(occ)) — the unique position where EVERY input cell
  lands inside the template (uniqueness verified over data; no ArgMax).
- Class colors: S4 = Conv(IV, K4 (4,1,5,5)), C4 = Conv(occ, K4);
  cols = ReduceSum(S4*center)/Max(ReduceSum(C4*center),1) — sum/count
  division is exact in f16 for integer results <= 9.
- Stamp: V = ConvTranspose(center*cols (1,4,10,10), K4, pads 2) — ConvT
  places kernels UNFLIPPED, so Conv and ConvTranspose share the SAME
  (4,1,5,5) initializer. Pad(value=100) + Equal palette.

Params 174, memory 12334.

## planes modernized (cost 8229, was 12508, +0.42)
in9 Slice (1,9,10,10) f32 3.6K + Cast 1.8K + two vals/ones Convs
replaced by two dummy-operand einsums (1,1,10,10) + casts (1.2K total).
Everything else unchanged. The sweep pattern #1 from findings.

## r173 WIN — general u8-conversion sweep: 8202 -> 7502 (+gain, claude-derive). 266/266 exact.
`/tmp/u8_convert.py 20` -> dtype-only replica: value/mask/coord planes (range_probe u8-safe, non-neg int <=255) cast to u8, float-only locks (MatMul/Einsum/ReduceSum/Conv/Div/Mod/TopK) kept float, boundary Casts auto-inserted, dual-role consts split. Found by the full u8_convert sweep (scan_dtype heuristic had missed it).

## r-pending WIN -- fuse redundant bool->u8->f16 Cast chains: 7502->7402 [claude-derive]
`work/fuse_cast_chains.py 020`. Dropped pointless interior u8 cast(s) wedged before an f16 cast (ng_c_*/_v_*). bool->u8->f16 == bool->f16 byte-identically => hidden-safe. See findings tick 7.
