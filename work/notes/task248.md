## REFRAME+U8 (lever J+L): 4393->4093, +0.0707. Value-guard blocker was neg1=-1 (Where-else sentinel -1), a PURE out-of-grid sentinel only Equal'd vs palette -> reframe -1 to +100 (also not-in-palette, byte-identical output) lifts the <0 guard, then f16->u8 demote. DISABLE_ALL exact. Function-preserving twice over (sentinel invisible to output + dtype-only) => hidden-safe. /tmp/reframe_demote.py <N> <old> <sentinel-init>. See findings lever (L) reframe ext.

# task248 — bouncing diagonal ray (billiard reflection)

**DONE: 6510 → 4393 (+0.39, claude-derive, r79-pending). 13/13 exact.**
Build `scratch_task248_billiard.py`. H=10, W in 2..10, palette {0,1}.
(Phantom-dry. ONLY 13 examples — low arc-gen coverage; see hidden-set note.)

## Rule (numpy-verified 13/13)
A single colour-1 seed sits at the bottom-left (always (9,0) in all 13 examples).
It shoots a diagonal ray UP-RIGHT that bounces off the left/right walls (billiard /
light-ray reflection); every cell on the path becomes 1. Exactly one 1 per row.
Closed form: per row r, the column is a TRIANGLE WAVE
`c[r] = (W−1) − |((sc+sr−r) mod 2(W−1)) − (W−1)|`  (sr,sc = seed row/col; W = width).

## ONNX construction (Einsum-crop 10×10 + triangle wave — 4393)
- Presence plane G = Einsum(ones10) → in-grid mask (incl value-0 cells); seed plane
  S = Einsum(channel-1 selector `eye(10)[1]`) → 1 at the seed.
- W = count of in-grid columns (ReduceMax over rows of G, >0, ReduceSum).
- seed sr,sc via ArgMax of S's row/col projections (ReduceMax then ArgMax).
- per-row column index in int64: phase = (sc+sr) − iotaR; ph = Mod(phase, 2(W−1));
  c = (W−1) − Abs(ph − (W−1)). (int64 Mod + Abs work in local ORT.)
- place: `Equal(iotaC(1,N), ccol(N,1))` → one 1 per row; `Where(ray,1,0)` then
  `Where(ingrid, ·, −1)` sentinel; `Equal(outv, pal)` re-one-hots; Pad 10→30.

## Hidden-set assumptions (ELEVATED RISK — only 13 local examples)
- Seed always bottom-left, ray always up-right, H=10, W∈2..10, single seed, W≥2
  (period 2(W−1)>0). Net detects seed+W generally so it handles any W and any single
  seed position with up-right launch. If the hidden set launches a different direction
  or W=1, it will miss — but the verify round REVERTS cleanly (bounded downside). It
  KEEP/REVERT-banks in r79; trust only after the anchor confirms.

## Reusable trick (added to findings.md)
BILLIARD / TRIANGLE-WAVE RAY: a ray bouncing in [0,W−1] has position
`(W−1) − |(t mod 2(W−1)) − (W−1)|` at step t — a pure Mod+Abs closed form, no Loop.
Use a per-row/col iota for t and broadcast-Equal against a column iota to paint the
single hit per line. W (the reflection period) is a runtime scalar via ReduceSum.

Build: `scratch_task248_billiard.py`.

<!-- team-merge-note -->
## team-merge adoption (2026-06-16): cost 4093→1839 (+0.800 pts)
Adopted byte-exact net from `submission-from-team/` (local train+test+arc-gen exact; opset 13).
- ops: ReduceMaxx4, Subx4, Slicex2, Greaterx2, Andx2, Equalx2, Castx2, Mulx1, ReduceSumx1, Addx1
- working mem by dtype: bool:1230B, f32:448B, f16:106B
- dominant tensor: path_full [1, 1, 30, 30] bool (900B)
- optimization landed on: low-precision bool planes; works on ~1x1 crop, Pad to 30 (output-free); reduced-channel intermediate C=1; reduction-based feature extraction
