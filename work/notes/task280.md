

## r210 WIN — crop-front the occupancy ReduceSum: 66507 -> 63499 (+0.0463, WALL) [claude-derive]
`scratch_task280_cropfront.py`. active_full_f = ReduceSum(input, axes=[1]) -> [1,1,30,30] f32
(3600B, the single largest tensor), SOLE consumer = static Slice[0:1,0:1,0:20,0:20] -> active_f20
[1,1,20,20]. Folded both into ONE 4-operand Einsum 'nchw,hp,wq,x->nxpq' (input, crop=eye(30)[:,:20]
shared both axes, dummy ones1[1] for the size-1 channel) computing the 20x20 occupancy DIRECTLY.
Byte-identical (pure ReduceSum-then-Slice arithmetic, no grid-size assumption) => hidden-safe even
on this WALL task. Drops the 3600B full plane (active_f20 stays 1600B f32, input-read-locked).
NOTE: active_bool feeds 3 Ands (hext_h/vext_v/ch0_out_b) = LOAD-BEARING masks (out-of-grid cells
for sub-20 hidden grids). Did NOT eliminate the branch as 'all-ones' -> that would be a WALL overfit
risk. Crop-front is the only hidden-safe lever here.

## r-pending WIN — u8 output-frame demote: 63499 -> 60700 (+0.045, WALL) [claude-derive]
`scratch_task280_u8frame.py`. The output frame `Cast(bool->f16) x3 (ch0_out/ch2_out/ch3_out) +
zero_ch init -> Concat out20[1,4,20,20] f16 3200B -> Pad -> output` is the ONLY self-contained
u8-safe cluster. Retargeted the 3 casts f16->UINT8 (bool->u8 = guaranteed 0/1-lossless) + recolored
zero_ch init -> u8. opset 17 already => Pad input-form, NO bump. Save 3*400+1600 = 2800B.
FOOTGUN: `ZERO` (Pad constant_value) is SHARED by all 15 Where gates + a Greater -> recoloring it
breaks them (Where T param f16 vs u8). Fix: leave ZERO f16, add dedicated u8 scalar `ZERO_u8`, rewire
ONLY the Pad 3rd input. zero_ch feeds only the Concat so recoloring it in place is safe.

## FLOOR MAP (probed all 81 f16 planes' ranges over 267 ex; DON'T retry)
- 30 label planes (pool_*/lab_*/seed_0/lab_min/max) carry indices up to 379 > 255 => fp16 IS their
  floor (~24KB, intrinsic to the connected-component flood). u8 impossible.
- coordinate planes ([0,19], numerically u8-safe) are produced by ReduceMin/Max on the f16 ±10000
  SENTINEL planes => born f16; a post-Reduce Cast adds a plane that eats the saving = boundary-locked.
- active_f20 f32 = Einsum(input) input-coupling-locked. 6 Subs are signed (hidden underflow risk).
  => the u8 frame above is the last clean dtype lever; remaining cost needs a structural redesign.

<!-- team-merge-note -->
## team-merge adoption (2026-06-16): cost 60700→53711 (+0.122 pts)
Adopted byte-exact net from `submission-from-team/` (local train+test+arc-gen exact; opset 17).
- ops: Wherex33, Andx22, MaxPoolx15, Orx10, ReduceSumx9, Greaterx9, ReduceMaxx9, Notx7, Equalx6, Subx6
- working mem by dtype: f16:27900B, bool:15646B, f32:8400B, i8:880B
- dominant tensor: active_full [1, 1, 30, 30] f32 (3600B)
- optimization landed on: low-precision f16 planes; works on ~1x1 crop, Pad to 30 (output-free); reduced-channel intermediate C=1; reduction-based feature extraction
