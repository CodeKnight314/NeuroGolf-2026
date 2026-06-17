# task083 — DRY PASS (current 1800 stands)
Mirror-tile 3x4 -> 6x8 ([[A, lr(A)],[ud(A), udlr(A)]]). Designs tried on
paper: flat-Gather table (1,10,13)+900-param idx2d ~1.9K; two-driver f16
ConvTranspose with 4 flipped kernels ~3.4K; slice-flip-concat ~4.8K. Current
1800 already beats all; floor 1119 looks unreachable. Same verdict applies
to task108 (x2 block upsample, also 1800): ConvT-dilate ~9.7K, gathers worse.

<!-- team-merge-note -->
## team-merge adoption (2026-06-16): cost 1800→864 (+0.734 pts)
Adopted byte-exact net from `submission-from-team/` (local train+test+arc-gen exact; opset 13).
- ops: Gatherx2, Einsumx1, Castx1, Equalx1, Padx1
- working mem by dtype: bool:480B, u8:84B, f32:48B
- dominant tensor: tile_onehot [1, 10, 6, 8] bool (480B)
- optimization landed on: low-precision bool planes; works on ~4x4 crop, Pad to 30 (output-free); Einsum/Conv value-plane collapse
