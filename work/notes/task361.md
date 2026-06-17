# task361 — diagonal/rotation morphology (cost 15217 -> 11337, +0.312 ADOPTED, PENDING r182). 266/266. WALL.

FIXED 10x10. Value+selector net: Slice->Conv(ci color value) -> Greater(M mask) -> AveragePool
3x3/2x2 (P3/Q "all-neighbours-set" morphology) -> position ReduceSums -> INT32 selector arithmetic
(two_cr/cc, four_cr/cc, Equal -> rotation-selection matrices Fr4/Fc4/A4/B4) -> MatMul/Max rotations
(rot180, rot90) -> Max combine -> +bias re-onehot Equal(palette) -> Pad 30.

## THE WIN: FULL f32->f16 chain demotion via opset 13->14 bump (same vein as [[task356]]/[[task273]]).
The ~20 single-channel f32 [1,1,10,10] value planes (6000B) + ci -> f16; flip the 7 value-chain
Cast to=1(f32) -> to=10(f16); demote 8 f32 consts (half/r_grid_f/c_grid_f/one_s/two_s/bias_cast/
_boolmask_where_zero); insert ci_h=Cast(ci->f16) feeding Greater/MatMul/Max; reroute. KEEP int32:
x_color_10 [1,9,10,10] 3600 (input-reader), ci (Conv output, +ci_h), W_ci (Conv weight), and the
whole int32 selector chain (Cast to=6, int Equal/Sub/Add/Mul). f16 AveragePool+Max+MatMul all OK
@opset14 (probed). 15217 -> 11337.

## TWO FOOTGUNS (both caused a 0/266 then fixed):
1. **almost_one=0.9999 ROUNDS UP TO 1.0 in f16** -> Greater(full_count_avg=1.0, 1.0)=False breaks
   ALL detection (0/266). FIX: set the AvgPool threshold to **0.95** -- cleanly between the partial-
   count max (8/9=0.889 for 3x3, 3/4=0.75 for 2x2) and the full-count avg (~1.0); detects full-count
   ONLY, identical to 0.9999, and robust to f16 AvgPool reciprocal rounding. Generic .astype(f16) on
   a near-1.0 threshold is UNSAFE -- recompute it into the safe band.
2. **bias_cast=0.1** (truncation nudge before Cast-to-int) is NOT f16-exact (0.09998) but IS SAFE:
   int + 0.09998 still truncates to the same int (nudge stays in (0,1)). 266/266 confirms.

WALL but function byte-identical (dtype-only; wall risk is RULE overfit, untouched). builder:
scratch_task361_f16.py. The f16 AvgPool-threshold-recompute is the reusable new sub-lever.

<!-- team-merge-note -->
## team-merge adoption (2026-06-16): cost 11337→10782 (+0.050 pts)
Adopted byte-exact net from `submission-from-team/` (local train+test+arc-gen exact; opset 13).
- ops: Castx11, Mulx8, Addx8, ReduceSumx6, Equalx5, Greaterx4, Maxx4, Divx4, MatMulx4, Slicex3
- working mem by dtype: f16:4736B, f32:4000B, bool:1682B, u8:100B
- dominant tensor: idx30_f0 [1, 1, 30, 30] f32 (3600B)
- optimization landed on: low-precision f16 planes; works on ~1x1 crop, Pad to 30 (output-free); reduced-channel intermediate C=1; Einsum/Conv value-plane collapse; reduction-based feature extraction
