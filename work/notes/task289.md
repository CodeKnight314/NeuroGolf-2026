# task289 — variable kx upscale (cost 3515, was 22462, +1.85)

Rule: 3x3 input, output = nearest-neighbor upscale by k = number of DISTINCT
nonzero colors (k in 2..5 across data; np.kron(i, ones(k,k))). Verified 267/267.

Construction (params 89, memory 3426, fp16):
- k = ReduceSum(Cast(Greater(counts, .5)) * [0,1,1,...]) from free counts.
- Expansion matrix computed at runtime: E[r,j] = (r >= j*k) & (r < (j+1)*k),
  built as GE(iota(30,1), k*[0,1,2]) & Less(iota, k*[1,2,3]) -> (30,3) bool ->
  Cast f16. E^T built the same way from transposed iotas (NOT via Transpose).
- x3 = Slice(input, 0:3, 0:3) -> Cast f16.
- out = MatMul(E, x3) (1,10,30,3) f16 1800B, then MatMul(., E^T) -> "output".

KEY FINDING: scorer accepts FLOAT16 graph output — the final MatMul writes
f16 one-hot directly to "output" for free. No palette tail, no f32 cast-back.

<!-- team-merge-note -->
## team-merge adoption (2026-06-16): cost 3515→1987 (+0.570 pts)
Adopted byte-exact net from `submission-from-team/` (local train+test+arc-gen exact; opset 13).
- ops: Slicex2, Castx2, Gatherx2, MaxPoolx1, ReduceSumx1, Maxx1, Greaterx1, Divx1, Minx1, Wherex1
- working mem by dtype: u8:1045B, f32:440B, i32:368B, i64:72B, bool:1B
- dominant tensor: colour_grid [1, 1, 30, 30] u8 (900B)
- optimization landed on: low-precision u8 planes; works on ~1x1 crop, Pad to 30 (output-free); reduced-channel intermediate C=1; reduction-based feature extraction
