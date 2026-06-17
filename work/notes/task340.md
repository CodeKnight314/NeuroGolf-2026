# task340 — color-magnet borders (SOLVED, 266/266)

cost 49142 (blend-biohack44) -> 18303 (claude-derive,
scratch_task340_magnet.py), gain +0.99.

## Rule (derived from data, numpy-verified 266/266)
Framed box (<= 20x20): top/bottom/left/right borders each one solid
color, corners 0. Interior dots fly to the border matching their
color: top/bottom -> (1, c)/(H-2, c); left/right -> (r, 1)/(r, W-2).
Dots with no matching border VANISH. No landing collisions (probed
all 266).

## Architecture (18303 = 696 params + 17608 B, 20-frame)
- V1-domain einsum plane; H-1/W-1 via ReduceMax row/col flags +
  rev-Gather ArgMax.
- Border colors = 4 double-Gather cell probes: (0,1), (1,0),
  (H-1,1), (1,W-1). NOTE: Gather index consts must be 1-D ([0], [1])
  — 0-d indices drop a rank and the chained axis-3 Gather dies.
- interior = outer And of (1 <= iota < H-1 / W-1); clear dots with
  ONE Where(interior, 1, Vh).
- Per side (4x): Equal(Vh, sidecolor) & interior -> cast ->
  ReduceMax line flag (row flag for left/right, col flag for
  top/bottom) -> Greater -> And with landing-line vector (iota ==
  1 / H-2 / W-2) -> Where(mask, sidecolor, VO) chain.
- Pad to 30 (fill 0), Equal pal1.

## u8 VALUE+MASK chain golf (18263 -> 13140, +0.33, claude-derive, r143-pending). 266/266. scratch_task340_u8.py
Nearly the WHOLE net is value-plane (colours 1..10) + {0,1} presence masks, built by Gather/
Where/Equal/ReduceMax/Pad — all u8-OK @opset14. f16->u8 halves the chain. DIRECT t16 = Cast(t15
f32 -> u8) is byte-exact (einsum on one-hot -> exact integers; verifier 266/266). LOCKED f32: t15
(einsum, input-coupling). KEPT f16: the index/coordinate chain (t20/t21/t24/t28/t29/t32/t49/t50 —
ArgMax/Less coordinate math; ArgMax kept off u8). TWO GENERIC SUB-LEVERS:
- SPLIT a dual-role const: i6=1.0 is BOTH a value (Where bg -> i6u8=1 u8) AND a coordinate const
  (Sub/Equal/GE vs ramps i12/i13 -> keep i6 f16). Make two copies, one per dtype zone.
- THRESHOLD COLLAPSE: i5=0.5 presence Greater -> u8 0 (>0.5 == >0 for non-negative ints; works
  for colour planes t17/t26 AND {0,1} masks t58/t65/t72/t79).
The f16->u8 lever applied to a WHOLE reflection/overlay net, not just the output tail.

## Hidden-set assumptions
- Grids <= 20x20; borders solid single colors with 0 corners; no two
  dots land on the same cell; no dot sits ON a border line.
