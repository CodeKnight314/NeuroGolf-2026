# task018 — rigid dihedral re-pose (SOLVED r43: 112359 -> 90163, +0.22)
RULE (266/266): each shape (wireframe: body color + EXACTLY 3 embedded
marker cells of distinct colors) is moved RIGIDLY — one of 8 dihedral
transforms + translation — so its markers land on the matching-color
scattered single cells; original erased. Placement UNIQUE per shape.
<=2 shapes/grid; <=2 singles per color; shapes never 8-adjacent
(min cheb gap 3); radius <=5 from the lex-min deg>=3 cell. The r42
dossier's "stretchy segments" was a mis-pairing artifact — with correct
shape<->target assignment everything is rigid (the two shapes in train0
have the SAME marker multiset and swap target groups; assignment falls
out of constellation geometry, not color sets).

ONNX (90163 = 2012p + 88151m... ~2300 nodes, opset 14, 24x24):
SCALAR-LAND PIPELINE (scalar ops cost ~2B each — node count is free):
- seeds = nz & deg>=3 (ONE Conv on Cast(nz); constellations <=3 cells
  can never reach deg 3; every shape has such a cell — mined).
- 2 slots: lex-min seed (32r+c score), 11x11 window double-Gather,
  flood = 4x [MaxPool5x5 * wnz] (jump-2 dilation safe at gap>=3),
  flood stamped back to canvas to exclude slot-2 seeds.
- body color = window histogram argmax (Equal vs (9,1,1) palette +
  ReduceSum; body>=2 > markers=1); 3 marker peels (16i+j score);
  marker colors via clamped scalar window gathers.
- candidates = Equal(V, c0) & ~floods, lex-min/max (<=2 mined).
- validity for 8D x 2 cands: markers 1,2 read from VF = V + 100*floods
  (one read = color match AND non-shape check); transformed window-bbox
  corners inside grid extent (row/col-reduced occupancy). First-valid
  via reverse Where fold (D-major, cand-minor).
- redraw: 8 window variants (3 rev11-Gathers + 4 Transposes; U_D[i,j] =
  W[Dinv(i-R,j-R)+R]), Equal(seld)-folded select, gate folded into the
  11x11 window, stamp via double Gather at base = t0 - D(rel0), Max
  merge. Base canvas = ZEROS (every single gets covered by a marker).
GOTCHAS hit: deg conv must use nz not occupancy (in-grid empties are
occupied!); opset-14 ReduceSum axes is an INPUT; misdeclared scalar
value_info shape breaks the scorer's shape inference; clamp ALL dynamic
scalar gathers (negative idx wraps, OOB crashes).
Cost is fat (~89K) — canvas-plane Wheres + per-slot window machinery;
floor ~70K with more squeezing if ever revisited.
Scratch: scratch_task018_repose.py; sim /tmp/ng/onnxsim018d.py.


## cse/fold win (90163 -> 86886, +0.037, golfsearch, r179)
golf_one cse+fold deduplicated repeated subexpressions in this 1726-node net (the highest-cost net in
the submission). Function-preserving (no dtype/shape change, pure CSE + constant-fold) => hidden-safe
despite WALL. u8 is floored here (correlation/distance planes exceed u8 range); the structural CSE lever
is the only thing that moved it. LESSON: re-run golf_one cse/fold on the HIGHEST-NODE-COUNT nets (not
just highest-cost) — repeated-subgraph dedup is a separate vein from dtype/crop and is NOT fully mined.

<!-- team-merge-note -->
## team-merge adoption (2026-06-16): cost 86886→83256 (+0.043 pts)
Adopted byte-exact net from `submission-from-team/` (local train+test+arc-gen exact; opset 16).
- ops: Addx156, Andx123, Castx84, Mulx78, Wherex74, Subx68, Maxx56, Equalx55, GreaterOrEqualx52, LessOrEqualx52
- working mem by dtype: f16:55006B, bool:12480B, f32:7240B, u8:4614B, i64:1744B
- dominant tensor: any_colour [1, 30, 30] f32 (3600B)
- optimization landed on: low-precision f16 planes; works on ~1x1 crop, Pad to 30 (output-free); Einsum/Conv value-plane collapse; reduction-based feature extraction
