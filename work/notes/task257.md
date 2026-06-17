# task257

<!-- team-merge-note -->
## team-merge adoption (2026-06-16): cost 1077→599 (+0.587 pts)
Adopted byte-exact net from `submission-from-team/` (local train+test+arc-gen exact; opset 13).
- ops: Slicex4, Castx4, Wherex4, Equalx1, Padx1
- working mem by dtype: f32:256B, bool:224B, u8:64B
- dominant tensor: onehot4 [1, 10, 4, 4] bool (160B)
- optimization landed on: low-precision u8 planes; works on ~4x4 crop, Pad to 30 (output-free)
