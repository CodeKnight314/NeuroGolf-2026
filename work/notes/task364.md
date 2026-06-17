# task364 — tree topology recolor (cost 76538 -> 51856, +0.39) UNPARKED

Rule: 1-px rectilinear trees (color 3): L (1 turn) -> 1, T (branch) -> 2,
Z (2 turns) -> 6. Verified 266/266. Grids <= 20x22.

Two designs FAILED before the working one — record for posterity:
- v1: Z-witness Conv marking ONE turn of the pair + 6-iter class flood:
  the far end of the comp can be 8+ masked steps from the single witness.
- v2: double max-flood of (max turn-id, max 512-id) + per-cell decode
  maxid+minid: decode needs the FAR turn's id at every cell = diameter-12
  propagation. Per-cell aggregate decodes do NOT fix the radius problem;
  only seed PLACEMENT does.
- v3 (works): mark BOTH middle-segment END cells of the Z pair: 7-channel
  Conv on Concat(turn, M), channel (d, j in {1,d-1}) = 8*T@-j + 8*T@(d-j) +
  sum M between + bias -(16+d-1), score==0 iff true pair (clean run implies
  same comp; d=2..5, data 2..4). Every turn then has a 6-seed adjacent ->
  flood depth back to 5 (measured; 6 iters).
- Seeds max(1*turn, 6*pair, 10*branch) — branch DOMINATES via 10 + LUT
  Gather {0,1,6,10}->{0,1,6,2} (a T containing a clean turn pair can't
  misclass). turn = M & (nv*nh == 1) (one Mul replaces 4 bools).
- Flood = Mul(MaxPool3(s), M) — sep >= 2 so 3x3 masked dilation never leaks.
- Equal palette at 20x22 + bool-Pad free output.

Params 354, memory 51502. Remaining fat: pair convs 12.3K, flood 10.6K,
Equal 4.4K — a segment-max primitive cheaper than per-d Conv channels would
unlock another ~8K.

## u8 DTYPE GOLF (r137+, claude-derive): 51856 -> 46052 (+0.12)
The flood loop (12 planes) + decode (V/V1/V2) carry only small exact ints
{0,1,2,6,10} and the row/col out-of-grid sentinel 100 (max V2 = 6+100+100 =
206 < 256), so cast that whole sub-chain f16->u8 (880B->440B each, ~5.8K saved).
Morphology byte-identical -> a pure dtype pass the prior 2 dry passes (which
chased RULE redesigns/segment-max) walked past. Build: scratch_task364_u8.py.
BOUNDARY DETAIL that made it work: ORT has NO uint8 elementwise **Max** kernel
(probed NOT_IMPLEMENTED), and the seed combine is Max(turn, 6*pair, 10*branch),
so seeds STAY f16; insert ONE Cast(s_f16->u8) + a u8 tree-mask M8=Cast(Mb,u8)
for the flood Mul, then everything downstream is u8. The Conv head (mask/NV/NH/
7-ch pair convs/turnf-into-Concat) is float-locked (Conv I/O). u8 kernels
confirmed: MaxPool/Mul/Add/Equal/GreaterOrEqual/Cast/Gather/Pad. Remaining fat
unchanged: pair convs 12.3K (float-locked) + eq bool 4.4K (1B-locked); the only
further lever is still the unbuilt cheaper segment-max primitive (~8K).

## r162 ONE-HOT COLLAPSE (claude-derive): 46052 -> 42553 (+0.079)
Tail Equal(t75 u8 value)->t76[1,10,20,22] bool 4400B->Pad->output collapsed to
Pad(t75->[1,1,30,30], cval=100 ∉palette[0..9])->Equal(palette)->output free. Removes t76,
adds t75p 900B. Byte-identical (pad band -> Equal(100,·)=empty). NEVER tried in 9 prior
passes (they chased the rule/flood/u8, not the output assembly). Remaining fat unchanged:
pair convs t32/t34 f16 12.3K (Conv-locked; segment-max redesign = the only remaining lever),
seed Max-chain f16-locked. Tool: work/collapse_onehot.py.

## DRY (claude-derive, 2026-06-15) — confirmed 3 remaining fat tensors are ALL hard walls
Profiled the post-r162 net (cost 42553 = 355p + 42198m). The fat:
- t32,t34 = pair Convs [1,7,20,22] f16 = 6160B each = 12320B (29%). Conv-locked.
  THE segment-max target, but 2 prior passes already failed it (v1/v2 above). NOT re-tried.
- t11 [1,1,20,22] f32 1760B = Slice(input) — reads raw f32 `input`. INPUT-COUPLING WALL
  (casting input first adds a [1,10,30,30] plane >> 1760B saved). u8_convert correctly skips.
- t31 [1,2,20,22] f16 1760B = Concat -> the 2 pair Convs. CONV-INPUT-LOCKED (no u8 Conv kernel).
- t60 [1,1,20,22] i32 1760B = Cast(t56) -> Gather INDEX. Gather constrains Tind to i32/i64;
  i32 already the cheaper. INDEX-LOCKED.
- flood = 6x[MaxPool3 -> Mul] u8 ~5.3K, depth-6 measured-necessary (diameter 12). Can't cut.
VERDICT: no orthogonal dtype/structural pocket remains. Only lever = the 2x-failed segment-max
(replace per-d pair-Conv channels with a cheaper segment primitive ~ -8K, +0.21) OR drop d=5
channels (data 2..4) -- but that's a deliberate hidden-set coverage cut on a net that already
survived Kaggle; overfit-risky for +0.086. Both are high-effort/low-P or risky. Parking;
0.5^dry should sink this below fresher targets. Next agent: don't re-trace the 3 pockets.
