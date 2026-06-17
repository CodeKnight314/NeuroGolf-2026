# task066 — L/Z path router (SOLVED r46 session: 98102 -> 48011, +0.71)

RULE (reverse-engineered from banked model; numpy /tmp/ng/solve066.py
266/266): square 10..20 grid, ~50% 8-noise. Green 3-PAIR + red 2-PAIR
(2 cells each). Draw a 3-colored path from green to red:
- Rays from green along ITS OWN axis (horizontal pair -> left/right
  along its row; vertical -> up/down its column) to the NEAREST wall
  (8) strictly beyond green's bbox; BUS line = just before that wall.
- Path = seg3 (green's line, green edge <-> bus) + segb (bus line,
  green's fixed line <-> red's bbox-min fixed line) + seg2 (red's
  line, bus <-> red's near edge: r_min if bus below else r_max).
- VALID iff: wall found; bus strictly outside green's bbox; the cell
  just PAST red's line on the bus (r_fixmin +/- 1 toward far side) is
  a WALL (the "catch pocket"); path contains no 8s.
- DIRECTION: red strictly to one side -> that ray, fallback to the
  other if invalid; red overlapping green's span -> the FARTHER bus
  (tie -> the second direction), or whichever is valid.
- Paint 3 on EMPTY path cells only (markers/walls preserved).

ONNX (48011 = 131p + 47880m, opset 14, scratch_task066_router.py):
- V/Occ = 1x1 Convs (arange/ones); masks via Equal(Vh, c).
- bbox extremes: ReduceMax row/col-any -> Where(idx, +-999) -> Reduce.
  All index logic in INT32 scalar-land (Where/Min/Max/Add on () shapes).
- TURN TEST AS DOUBLE-GATHER: Gather the turn fixed-line row of m8h,
  then Gather at clamped bus col -> scalar. Clamp Min(Max(x,0),29) +
  separate in-range bool (banked burned 2D Equal-planes + ReduceSum
  per branch on this).
- CLEARNESS AS VECTOR MASKED-SUMS: gather green/red/bus lines of m8h
  ((1,1,30) each), range-mask, ReduceSum == 0. No 2D path-AND-m8.
- SELECT-THEN-BUILD: a_use XOR b_use proved from the banked selection
  algebra -> Where-select all segment scalars per orientation, build
  only 3 segment planes per orientation (outer products), gate by
  is_h/is_v. Banked built 12+ per-branch 2D planes.
- assembly: V2 = Vh + Occh + 3*paint, Equal pal(1..10) (Occ needed:
  grids vary 10..20, out-of-grid must stay all-zero).
GOTCHA fixed: f16 consts must be 0-d (np.float16(x), not [x]) or
every scalar comparison becomes rank-1 and the scorer's strict shape
inference fails (ready=False despite exact outputs).
Hidden assumptions (same as banked): colors {0,8} + markers 3/2,
markers are pairs (bbox logic), single marker per color.

## r173 WIN — general u8-conversion sweep: 48011 -> 40576 (+gain, claude-derive). 266/266 exact.
`/tmp/u8_convert.py 66` -> dtype-only replica: value/mask/coord planes (range_probe u8-safe, non-neg int <=255) cast to u8, float-only locks (MatMul/Einsum/ReduceSum/Conv/Div/Mod/TopK) kept float, boundary Casts auto-inserted, dual-role consts split. Found by the full u8_convert sweep (scan_dtype heuristic had missed it).

## r208 WIN — lever P2 strip-rebuild the occupancy plane: 40576 -> 37266 (+0.0851, WALL) [claude-derive]
`scratch_p2_occ.py 066 t18 t19 i1`. t18=Conv(input, ones) = occupancy [1,1,30,30] f32 3600B, sole consumer
Cast->u8 t19 (feeds Add). Rebuilt t19 = Mul of two ReduceMax(input) presence strips cast to u8 (occupancy
separable: ARC grid = solid rectangle). Drops 3600B for ~300B. Byte-identical (266/266 ready via the grader
port, which handles t066's all-zero-dummy quirk) => hidden-safe even on this WALL task. Other f32 readers
(MatMul/Einsum/Conv value+coord planes) remain reader-walled.

## r-pending WIN -- fuse redundant bool->u8->f16 Cast chains: 36830->36530 [claude-derive]
`work/fuse_cast_chains.py 066`. Dropped pointless interior u8 cast(s) wedged before an f16 cast (ng_c_*/_v_*). bool->u8->f16 == bool->f16 byte-identically => hidden-safe. See findings tick 7.

<!-- team-merge-note -->
## team-merge adoption (2026-06-16): cost 36530→19285 (+0.639 pts)
Adopted byte-exact net from `submission-from-team/` (local train+test+arc-gen exact; opset 13).
- ops: Castx58, Andx45, Wherex36, LessOrEqualx16, GreaterOrEqualx15, Orx14, ReduceMaxx11, Greaterx11, Gatherx10, Equalx8
- working mem by dtype: bool:9816B, f32:7852B, u8:1446B, i64:80B
- dominant tensor: idx [1, 1, 30, 30] f32 (3600B)
- optimization landed on: low-precision bool planes; works on ~1x1 crop, Pad to 30 (output-free); reduced-channel intermediate C=1; Einsum/Conv value-plane collapse; reduction-based feature extraction
