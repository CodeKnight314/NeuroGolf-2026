# task092 — dot-pair segments (SOLVED, 265/265)

cost 46141 (blend-ds, 49 nodes) -> 24743 (claude-derive,
scratch_task092_segments.py), gain +0.62.

## Rule (decoded from banked channel-parallel graph, verified 265/265)
Per color: if all its dots share a row -> draw horizontal segment
(min..max col) in that color; share a column -> vertical; single dot
-> nothing. Vertical segments paint OVER horizontal ones, both over
input. Grids up to 30x30 (full frame).

## Architecture (24743 = 93 params + 24650 B)
- Channel-vectorized extents like banked: rowany/colany ReduceMax
  (1,10,30,1)/(1,10,1,30) f32; r0/r1/c0/c1 via ArgMax with
  select_last_index=0/1 (FIRST/LAST extraction in one op each).
- isvert = eq(c0,c1)*(1-eq(r0,r1))*has; ishoriz symmetric (all
  (1,10,1,1) f16 minis).
- KEY GOLF vs banked: never materialize (1,10,30,30) one-hots.
  Segment value planes = f16 Einsum channel contraction
  "bcry,bcyx->byrx" of gated (1,10,30,1) row masks x (1,10,1,30) col
  masks; V1 values 1..10 baked into one factor. Channel 0
  self-neutralizes (its fake "segment" paints V1=1 = empty onto empty
  cells).
- VO = Where(vert>.5, Vvert, Where(horiz>.5, Vhoriz, V1conv)); Equal
  pal1 (no Pad, full frame).

## Hidden-set assumptions
- One collinear dot set per color (two same-orientation segments of
  different colors never overlap a cell — banked one-hot Where breaks
  there too).

<!-- team-merge-note -->
## team-merge adoption (2026-06-16): cost 24743→20797 (+0.174 pts)
Adopted byte-exact net from `submission-from-team/` (local train+test+arc-gen exact; opset 17).
- ops: Equalx7, Wherex4, Castx3, ReduceSumx2, ReduceMaxx2, CumSumx2, Einsumx1
- working mem by dtype: f16:7200B, f32:6000B, bool:4200B, u8:3360B
- dominant tensor: label [1, 1, 30, 30] f32 (3600B)
- optimization landed on: low-precision f16 planes; reduced-channel intermediate C=1; Einsum/Conv value-plane collapse; CumSum prefix trick; reduction-based feature extraction
