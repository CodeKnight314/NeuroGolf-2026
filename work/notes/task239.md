# task239 — color-count histogram (cost 7588, was 32234, +1.44)

Rule: output H = max count, W = #distinct colors; column j = j-th most
frequent color as a top-aligned bar of its count. No zeros in inputs, no
count ties in data (asc-color tiebreak built in via strict lower-tri And).

Construction (params 262, memory 7326):
- rank[ch] = ReduceSum(Greater(counts_d, counts_ch)) + tie correction.
- Whole render = ONE f16 MatMul: A (1,30,12) rows=r: [Less(r, count_ch) per ch
  | r>=maxcount | 1]; B (1,12,30) cols=j: [val_ch * (rank_ch==j) | 100 |
  100*(j>=ncol)]. v = A@B gives bar colors inside the region and >=100
  outside (row-overflow + col-overflow channels), so Equal(v, palette 0..9)
  -> BOOL (1,10,30,30) output FREE, with ch0 correct at in-region empty cells
  (v=0 there). Comparisons built directly in (1,30,10)/(1,10,30) layouts —
  no transposes.

## r160 (claude-derive) f32->f16 value-chain golf 7588 -> 7084 (+0.069), 267/267 exact, gated+adopted
t15=ReduceSum(input) input-coupling f32 (feeds reshapes/compares -> bool). RECOVER: three Cast(bool->
f32) {0,1} MASK planes flip free -- t18=Cast(Greater(t16,t15)) + t21=Cast(And(Equal(t16,t15),i5))
(400B each [1,10,1,10]) + t35=Cast(Greater(t15,i3)) (40B). Flip to=1->10; their ReduceSum count chains
t22/t23/t24/t39 + t36/t38 -> f16; Equal(i9,t39)/GreaterOrEqual(i9,t38) bool with i9->f16. MatMul side
(t33/t46/t47) already f16; t15/t16/t25/t28/t30 stay f32. No boundary casts. All vals int<=24 f16-exact.
LESSON (3rd confirmation, w/ 128+221): Cast(bool->f32) {0,1} mask planes are the cleanest f16 win --
flip the cast, retype only the compare consts they reach; ReduceSum/Equal/GE on {0,1}/small-int f16 exact.

<!-- team-merge-note -->
## team-merge adoption (2026-06-16): cost 7084→1930 (+1.300 pts)
Adopted byte-exact net from `submission-from-team/` (local train+test+arc-gen exact; opset 13).
- ops: Reshapex5, Lessx3, Andx3, ReduceSumx2, Slicex2, TopKx1, Addx1, Equalx1, Greaterx1, Castx1
- working mem by dtype: bool:1612B, f32:144B, i64:120B
- dominant tensor: out_b [1, 10, 12, 5] bool (600B)
- optimization landed on: low-precision bool planes; works on ~1x1 crop, Pad to 30 (output-free); reduction-based feature extraction
