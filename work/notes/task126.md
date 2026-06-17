
## claude-derive DRY (2026-06-16): f32-Conv-of-input floored.
memprof: hole_raw=Conv(input,[1,10,3,3])->[1,1,28,28] f32 = 3136B = 65% of cost.
Conv of the f32 `input` is locked f32 (cast-after keeps the 3136B; crop needs a
bigger 10-ch input-slice; Conv output size fixed by 30x30 input). hole_raw ->
ReduceMax(ax2) -> col profile -> Greater(>0). cond[1,1,30,30] bool (900B) =
output mask; output=Where(cond,newcolor,input) already free. No value-plane
win (output is a recolor-Where, not a one-hot assembly). Floored; needs a
cheaper hole detector (rebuild) — see findings "f32-reduction-of-input floor".
