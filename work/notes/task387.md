# task387 — 2-color rectangle: 3x3 blocks + alternating-5 connectors (63558 -> 14473, +1.48) [claude-derive]
# (parked in memory as "symmetry-bloom, complex, 3 dry". WRONG — it's a clean 4-dot rectangle.
#  The fat net was automated-tag, NEVER principled. Re-derived from DATA per the META.)

Rule (numpy-verified 266/266): input has EXACTLY 4 dots = the corners of an axis-aligned rectangle,
in 2 colors with OPPOSITE corners the same color (so each edge joins two different-colored dots).
Output (same size, grids 14..18):
- each dot -> a 3x3 block: CENTER = own color, the 8-ring = the OTHER color.
- each rectangle EDGE -> a 5-connector along the shared row/col, strictly between the two blocks:
  color 5 at cells whose distance to the NEAREST dot (along the line) is EVEN and >=2.
  (=> gap between blocks even -> all 5; gap odd -> alternating, meeting at the midpoint.)
Confirmed it is NOT vert-flip/180/transpose; the structure is unambiguous. ndots==4, ncolors==2,
opposite-corner-same for all 266. NO connected-components, NO per-pair loop needed.

## Construction (14473) — the lean value-space build, N=18
- Vp1 = einsum value+1 plane (in-grid bg=1, color+1, out-of-grid 0). IG=Vp1>0.5, nz=Vp1>1.5 (dots).
- Vc = (Vp1-1)*nz = color at dots only.
- KEY TRICK (no cmin/cmax, no A/B region split): the two colors sum to S, and
  S = ReduceSum(Vc)/2 (4 dots = 2 of each color). One MaxPool3x3(Vc) = mp = the neighbor dot's
  color (0 off-block) AND the block footprint (mp>0). ring color = S - mp (the OTHER color),
  center color = mp (own). bc = Where(nz, mp, S-mp); Vblk = Where(mp>0, bc, 0).
- bbox r1,r2,c1,c2 of dots (rectangle => global). isDotRow=(iota==r1|r2), isDotCol likewise.
- connectors via 1-D PARITY in f32 (dodges the local fp16 Min gap): a=col-c1, b=c2-col,
  mn=Min(a,b), even = (mn - 2*Floor(mn/2))==0, zone = a>=2 & b>=2; horizCol=even&zone (1,1,1,N);
  vertRow analogous (1,1,N,1). h5 = isDotRow & horizCol, v5 = isDotCol & vertRow, conn5 = h5|v5.
- Vmid = Where(conn5, 5, Vblk); Vfin = (Vmid+1)*IG; Cast uint8; Pad to 30; Equal vs pal_u8 1..10.

## Reusable primitives (-> findings.md)
- TWO-COLOR SWAP WITHOUT ARGMIN: when a region must be painted the OTHER of exactly two colors,
  S = sum/2 of the (balanced) color samples; other = S - own. Kills the cmin/cmax + A/B split.
- NEIGHBOR-VALUE + FOOTPRINT IN ONE MaxPool: MaxPool3x3 of a sparse value plane gives, at every
  cell, the dominant neighbor value (0 off-footprint) — both "is in a block" (>0) and "which color".
- MIN-DISTANCE-EVEN CONNECTOR via 1-D parity planes (a=pos-lo, b=hi-pos, Min, Floor-parity), gated
  by zone a>=2&b>=2, broadcast against a 1-D isDotRow/isDotCol selector. f32 for the Min (fp16 gap).

## Hidden-set assumptions
4-dot 2-color rectangle (opposite corners same), grids <= 18 (-> N=18; arc-gen caps hard at 18,
105/261 exactly 18). 5-connector = nearest-even-distance rule. If hidden has !=4 dots / non-rect /
grid 19-20 this breaks (Kaggle verify reverts). Held 266/266 over train+test+arc-gen.
