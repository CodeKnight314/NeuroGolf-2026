# task339

<!-- team-merge-note -->
## team-merge adoption (2026-06-16): cost 884→450 (+0.675 pts)
Adopted byte-exact net from `submission-from-team/` (local train+test+arc-gen exact; opset 13).
- ops: Reshapex4, Slicex3, ReduceSumx1, TopKx1, Addx1, Lessx1, Equalx1, Andx1, Concatx1, Padx1
- working mem by dtype: bool:279B, f32:88B, i64:32B
- dominant tensor: out_b [1, 10, 1, 9] bool (90B)
- optimization landed on: low-precision bool planes; works on ~1x1 crop, Pad to 30 (output-free); reduction-based feature extraction
