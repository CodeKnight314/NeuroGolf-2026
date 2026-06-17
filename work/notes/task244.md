# task244 — lattice mirror downsample v2 (cost 5398, was 10486, +0.66) [claude-derive]

Rule (266/266): square lattice (N = K*sz + K-1, K in {3,4}) of solid
sz x sz color cells with full separator lines; output (K,K) = cell
color map FLIPPED left-right.

Build (scratch_task244_lattice.py, opset 14, ~30 nodes):
- separators via per-row Cauchy-Schwarz: N*sum(v^2) == sum(v)^2 AND
  sum>0 (vsum/vsq = einsums with chiota / chiota^2; beyond-grid zeros
  contribute nothing so the W-restricted CS form is automatic).
- sz = ArgMax(sep) (first separator row), p = sz+1.
- MIRROR IS ARITHMETIC: (K-1)*p = N-sz, so mirrored col j reads
  (N-sz) - j*p — careful, NOT N-sz-1 (off-by-one trap; N+1 = K*p).
- junk slots (K=3, j=3) go NEGATIVE -> Gather wraps in-bounds legally,
  NaN-masked by validity [i*p < N] outer And.
- reads: Gather(rows) (4,23) then Gather(cols) (4,4) — plain outer
  product, no GatherElements needed when row/col index sets are
  independent. Finish: Equal(chiota, Mn (4,4)) + free bool-Pad.

<!-- team-merge-note -->
## team-merge adoption (2026-06-16): cost 5398→5189 (+0.039 pts)
Adopted byte-exact net from `submission-from-team/` (local train+test+arc-gen exact; opset 17).
- ops: Equalx12, Orx8, Gatherx7, Andx7, Wherex5, Notx3, Reshapex3, ReduceMaxx2, ReduceMinx2, Divx2
- working mem by dtype: f32:4684B, bool:221B, i64:208B
- dominant tensor: colour_idx_f [1, 1, 30, 30] f32 (3600B)
- optimization landed on: low-precision bool planes; works on ~1x1 crop, Pad to 30 (output-free); reduced-channel intermediate C=1; Einsum/Conv value-plane collapse; reduction-based feature extraction
