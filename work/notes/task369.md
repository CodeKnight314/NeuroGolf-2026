# task369

<!-- team-merge-note -->
## team-merge adoption (2026-06-16): cost 7329→4035 (+0.597 pts)
Adopted byte-exact net from `submission-from-team/` (local train+test+arc-gen exact; opset 13).
- ops: Andx5, Castx4, Slicex2, Convx2, Greaterx2, Lessx1, Equalx1, Notx1, Orx1, Concatx1
- working mem by dtype: bool:2300B, f32:800B, f16:800B
- dominant tensor: out10_b [1, 10, 10, 10] bool (1000B)
- optimization landed on: low-precision bool planes; works on ~10x10 crop, Pad to 30 (output-free); Einsum/Conv value-plane collapse
