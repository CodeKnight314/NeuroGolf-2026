# task252 — nonzero cells in a fixed staircase region -> color 4 (cost 5420). FLOORED for safe golf.

## The banked net (3 nodes, opset 10, NO value_info -> profiler measures fg/cond)
- convw = [0,1,1,1,1,1,1,1,1,1]; fg = Conv1x1(input, convw) = nonzero mask (Sigma channels 1-9),
  [1,1,30,30] f32, values {0,1}. INPUT-READER -> forced f32 (3600B, the dominant memory cost).
- Thresh = [1,1,30,30] init, values {0, 1000} = a fixed per-cell STAIRCASE position mask
  (parity/diagonal structure; allow=0 / block=1000; 435 allow / 465 block; NOT row/col separable).
- cond = Greater(fg, Thresh): true where fg==1 AND Thresh==0 (= nonzero cell in the allow region).
- output = Where(cond, E4=onehot(color4), input). cond cells -> color 4, else keep.
cost 5420 = 920 params (Thresh 900 + convw 10 + E4 10) + ~4500 profiler mem (fg 3600 + cond 900).

## Why FLOORED for FUNCTION-PRESERVING golf (r203 audit, claude-derive)
- Thresh 900 params is the CHEAPEST encoding of the staircase. Computing it from iota (row/col
  index + parity + compare) would materialize one or more [30,30] intermediates (bool 900B / f16
  1800B each) + iota inits -> MORE than the 900 params it would save. Raw mask wins.
- fg (3600B f32) is the input-reader-f32 floor: detecting the nonzero mask needs a [1,1,30,30]
  f32 read of `input` (Conv/ReduceSum/ReduceMax all output f32). The nonzero mask is ARBITRARY
  per-cell (not a separable rectangle) so it CANNOT be strip-rebuilt like task192's in_grid.
- A PRINCIPLED diagonal-neighbor rebuild (dossier guess "exactly one diagonal neighbor") would
  need TWO [30,30] f32 planes (nonzero + Conv(nonzero, diag-kernel)) ~8100 > 5420. The position-
  mask trick is already the cheaper construction. Either way the floor is ~5420.
- cond (900B bool) is forced (Where needs the bool select). output is free.
- ONLY cheaper option = DROP Thresh, cond=Greater(fg,0.5) [all nonzero -> color4] = scalar thresh,
  saves 899 params (+0.18). But that is NOT function-preserving (changes output wherever a hidden
  nonzero cell lands on a Thresh==1000 block position) -> OVERFIT / hidden-risky. NOT taken.
DRY r203. Do not re-dump; the staircase mask is optimal and fg is an input-reader floor.
