# task357 — diagonal zigzag stripe recolor, 10x10 frame (cost 6572 -> 3671, +0.5824 r203) [claude-derive]

13 local examples (3 train + 1 test + 9 arc-gen), all exact. Variable grid W,H <= 10 at top-left,
recolored in a fixed 10x10 frame. opset 13, NO value_info (profiler measures intermediates).

## Rule (= banked net)
- in_grid occupancy = ReduceSum(input over channels) (=1 in-grid incl bg, 0 out-of-grid).
- W = ReduceSum(ReduceMax_rows(in_grid)) = grid width; period = 2*(W-1) (zigzag).
- Floor(Div) coordinate arithmetic on phase_f=[9..0] / pos_c=[0..9] builds a diagonal zigzag
  parity mask (target_c = (W-1) - |phase mod period - (W-1)|; |pos - target| < 0.5 = a marker).
- output ch1 = marker cells (color 1), ch8 = in-grid non-marker (color 8), rest 0. Concat 10
  bool channels -> [1,10,10,10] -> Pad to [1,10,30,30] = output (free).

## r203 WIN — CROP-FRONT the channel-sum (lever N-EXT, ReduceSum-over-channels variant)
`scratch_task357_cropfront.py`. The dominant cost was `in_grid_f_count_first` = ReduceSum(input
over channels) materialized at FULL [1,1,30,30] f32 (3600B) whose SOLE consumer is Slice to the
static [0:10,0:10] frame. Folded the channel-sum + spatial-crop into ONE 3-operand einsum:
  eg = Einsum('nchw,hp,wq->npq', input, crop10, crop10)   # crop10 = eye(30,10), SHARED both axes
  in_grid_f = Reshape(eg, [1,1,10,10])                    # einsum out is 3D [1,10,10]
computing the 10x10 occupancy directly. Byte-identical: the 10x10 frame is already committed by
the banked Slice (crop_en=[10,10]); out-of-frame input is 0 either way (function-preserving ->
hidden-safe). Drops the 3600B full plane + old Slice for eg(400B)+reshape(400B). Everything
downstream (in_grid_b, col_has, zigzag chain, Concat, Pad) UNTOUCHED. Dropped now-unused inits
crop_st/crop_en/axis_c (KEEP axes_hw -- also used by the w_f ReduceSum). 6572 -> 3671.

## tick41 WIN — INTEGER-BAND -> EQUAL COLLAPSE + integer-f16 (claude-derive) 3671 -> 3291, +0.109
`scratch_task357_eqf16.py`. dc_f probe-verified INTEGER (-9..9). Two surgical edits:
1. marker_b = And(Less(dc_f,0.5), Greater(dc_f,-0.5))  ==>  marker_b = Equal(dc_f, 0).
   Removed marker_b_upper + marker_b_lower (2x100B bool) and 2 nodes. -200B.
2. dc_f f32->f16 (integers, f16-exact): retype pos_c const f16, insert Cast(target_c_f->f16),
   Sub now f16->f16. dc_f 400->200B, + target_c_f16 cast 20B. -180B.
FLOOR REAFFIRMED: in_grid_f/col_has_f are {0,1} (f16-exact) BUT demoting them is NET-ZERO — eg
(Einsum of f32 input) stays f32 400B and the added Cast eats the saving; col_has_f also feeds
the f32 Div/Floor (quot_f FRACTIONAL — probe 0.056/0.062 — must stay f32). output_10 bool 1000B
is the structural re-onehot tail. So 3291 is the cheap-lever floor; further wins need an
algorithmic rebuild of the triangle-wave arithmetic.

## Floor now (pre-tick41)
eg(400) + in_grid_f(400) + output_10 [1,10,10,10] bool (1000) + ~7 bool 10x10 masks (~700) +
dc_f/abs_p f32 10x10 (~800) + scalars + crop10 (300p). Value-plane tail swap (pad a 10x10 value
plane to 30x30 = 900B + Equal) ties the current 1000B output_10 -> not worth it.
