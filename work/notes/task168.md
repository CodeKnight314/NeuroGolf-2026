# task168 — L-corner diagonal rays

**DONE: 20403 → 11987 (+0.53, claude-derive, r75-pending). 265/265 exact.**
Build `scratch_task168_corners.py`. Fixed 10×10. (Phantom-dry: only prior pass
was a harness-llm build fail — effectively never golfed.)

## Rule (numpy-verified 265/265, fixed 10×10, full palette)
For each **L-corner** = a cell with EXACTLY 2 same-colour 4-neighbours that are
PERPENDICULAR (one vertical, one horizontal): shoot a diagonal ray in the
**opening direction** = sum of the two arm vectors (e.g. arms up+right → ray
up-right (-1,+1)). The ray starts at corner+2·dir (skip the first adjacent cell)
and fills to the grid edge in the corner's colour. Original shape preserved.
(2–3 corners per grid; rays are fully DISJOINT — never overlap each other or the
original shape, verified.)

## ONNX construction (Conv-smear, disjoint Add-composite)
- Einsum-crop V plane (colour, weights arange0..9) to 10×10.
- 4 neighbour value planes via shift (Pad+Slice). **Shift sign:** to read
  V[r+da,c+dc] with `shift(src,a,b,k)`=src[r-k·a,c-k·b], pass a=-da,b=-dc
  (got this backwards first → 0/265; the corners were misclassified by 180°).
- same-mask = `Equal(V,Vneighbour) & (V>0)`; corner_d = armV & armH & ¬oppV & ¬oppH
  for each of the 4 diagonals.
- **Diagonal ray = ONE Conv per direction.** ccol_d = V·corner_d (corner colour
  at corners). Kernel (1,1,19,19): `K[9−k·a, 9−k·b]=1` for k=2..9 → Conv
  out[r,c]=Σ_k ccol[r−k·a,c−k·b] = the corner colour smeared along the ray to the
  edge. Works because rays are DISJOINT (no cell summed twice).
- composite `outV = V + ray_ur + ray_ul + ray_dr + ray_dl` (ADD — exact since
  disjoint, no f16-Max needed). Re-one-hot at 10×10, Pad → output.

## Hidden-set assumptions
- Always 10×10. L-corners have exactly 2 perpendicular same-colour neighbours
  (clean 3-cell L's; "exactly 2" enforced via the ¬opp terms). Rays disjoint and
  never hit the original. Max ray reach ≤9 (kernel sized 19×19 = full diagonal).

## Reusable trick (added to findings.md)
DISJOINT DIRECTIONAL RAYS via a single CONV per direction: kernel with 1s along
the anti-direction at the wanted offsets smears a seed value along that ray to the
edge in one op; composite disjoint rays with ADD (no Max/Where). Beats per-step
shift-OR doubling (~32 nodes → 4 convs).

Build: `scratch_task168_corners.py`.

## r173 WIN — general u8-conversion sweep: 11987 -> 11047 (+gain, claude-derive). 266/266 exact.
`/tmp/u8_convert.py 168` -> dtype-only replica: value/mask/coord planes (range_probe u8-safe, non-neg int <=255) cast to u8, float-only locks (MatMul/Einsum/ReduceSum/Conv/Div/Mod/TopK) kept float, boundary Casts auto-inserted, dual-role consts split. Found by the full u8_convert sweep (scan_dtype heuristic had missed it).

<!-- team-merge-note -->
## team-merge adoption (2026-06-16): cost 11047→7219 (+0.425 pts)
Adopted byte-exact net from `submission-from-team/` (local train+test+arc-gen exact; opset 13).
- ops: Castx7, Convx5, Greaterx5, Orx4, Slicex1, Subx1, Splitx1, ReduceMaxx1, Mulx1, Wherex1
- working mem by dtype: f16:2800B, bool:1700B, u8:1010B, f32:480B
- dominant tensor: out10 [1, 10, 10, 10] u8 (1000B)
- optimization landed on: low-precision f16 planes; works on ~1x1 crop, Pad to 30 (output-free); Einsum/Conv value-plane collapse; reduction-based feature extraction

## tick47 (claude-derive 2026-06-17): BROADCAST-CONSTANT COLLAPSE 7219->6229 (+0.1475), 265/265
The team-merge net stored the background one-hot as a full `bgplane (1,10,10,10) uint8`
= 1000-param Constant, used as the else-branch of `Where(painted(1,1,10,10), col_u(1,10,1,1),
bgplane)`. But bgplane is channel-0=1 / rest=0, CONSTANT across H,W. Since Where broadcasts
all three inputs, store it at reduced rank `(1,10,1,1)` = 10 params -> identical broadcast,
byte-exact, -990 params. LEVER (broadcast-constant collapse): any Constant operand of a
broadcasting op (Where/Add/Mul/Sub/Equal/...) that is invariant along a spatial/broadcast
axis can be stored with that axis = 1. Scan inits for shape (.,.,K,K)/(.,C,H,W) whose values
repeat along an axis; reshape to the unique slice. Cheapest where the full plane is big
(here 30x30 would be 9000). Distinct from CSE/dedup-init (this shrinks ONE const's footprint).

## Pass (claude-derive) DRY — near floor (full structural profile)
Profiled @6229: fat planes are all locked. bg32 (1,1,10,10) f32 400B = Slice(input) reader-floor;
cscore (1,4,10,10) f16 800B = 4-orientation corner Conv (Conv-locked); rs0-3 f16 200B each = the 4
diagonal ray Convs (each a 9x9 kernel with DIRECTION-SPECIFIC pads — can't merge into one grouped
Conv); tl/tr/bl/br f16 casts feed those Convs (Conv needs float). out10 (1,10,10,10) u8 1000B must
stay: Pad-after-Where zeroes the out-of-grid border, whereas pad-painted-first would write bgplane
(channel0=1) into the border and mismatch the all-zero expected border. Split-then-Cast beats
Cast-then-Split for the corner masks (checked). No >100B reducible plane. PARKED near floor.
