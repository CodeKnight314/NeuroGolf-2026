# task215 — Slice→ReduceSum fusion (reduce-fuse, tick 21)
Rule: count non-bg cells in row 3 (channels 1..9), threshold, build a shift index (bbox/flood family).
Old: `Slice(input)->row3c (1,9,1,30) f32 1080B` -> `ReduceSum(keepdims=0)->scalar`.
The slice + full reduction is a pure linear sum; FUSED into one
  psum = Einsum('ncHW,c,H->', input, chanmask[1..9], rowmask[row3])
contracting channels (mask 1..9), row (onehot row 3) and all W. Eliminates the 1080B slice plane
for chanmask(10)+rowmask(30)=40 params. opset 10->12 (Einsum). 2184 -> 1144 (+0.647).
