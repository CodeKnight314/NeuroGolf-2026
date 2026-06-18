# task268 — light cone through a box opening (SOLVED, 266/266)

cost 18865 (nemotron) -> 9357 (claude-derive,
scratch_task268_lightcone.py), gain +0.70.

## Rule (derived from data, numpy-verified 266/266)
Grids 5x5..10x10. A rectangular box OUTLINE of one color C has
exactly one gap in its wall (the opening). Output = input plus:
- fill the box INTERIOR (strictly inside the bbox) with 4;
- a rectangular BEAM the width of the opening, extending from the
  opening out to the grid edge in the opening's outward direction;
- two 45-degree diagonal CONE rays from the opening's two extreme
  cells, fanning outward.
All painted color 4, on EMPTY cells only (the shape C is preserved).

## Architecture (9357 = 364 params + 8993 B, 10-frame)
- V1 einsum (E10). C+1 = ReduceMax(V) (the only nonzero color);
  shape = Equal(V, Cval); empty = Equal(V, 1).
- bbox r0/r1/c0/c1 from shape row/col any-vectors x iota (max for
  hi, 9 - max((9-iota)*any) for lo).
- KEY INSIGHT — the opening is just the EMPTY cells on the bbox
  border: opening = (on bbox edge) & (inside bbox) & empty. The 3
  closed walls are all C (not empty), so only the open wall qualifies.
- Open side = ArgMax of the 4 border gap-counts (sum of opening on
  rEQr0 / rEQr1 / cEQc0 / cEQc1) -> one-hot bool flags. Span (lo,hi)
  = extents of the opening cols (top/bot) or rows (left/right).
- Beam + cone are pure iota comparisons + the two diagonals D1=r-c,
  D2=r+c. Per side, cone rays are two Equal(D1/D2, scalar) lines
  gated by the outward half-plane; e.g. TOP cone = (r<r0) & (D1==
  r0-lo | D2==r0+hi). Each side's paint AND'd with its bool flag,
  the four OR'd, OR interior, AND empty.
- KEY GOLF — every ray extends to iota 0..9 freely; masking the
  final paint by EMPTY (in-grid V==1) auto-clips each ray to the
  TRUE grid edge, since out-of-grid cells have V=0 != 1. No explicit
  edge bookkeeping per grid size.
- Combine in BOOL (gate each side mask by a (1,1,1,1) bool flag, OR)
  instead of f16 Mul+Add of per-side planes: 11270 -> 9357.
- Where(paintb, 5, V) [color4 -> V-value 5]; Pad 30; Equal palette.

## Footguns
- Where(bool_cond, f16, f16) is FINE (the missing-kernel gap is only
  for Where whose BRANCHES are bool).
- ReduceMax/ArgMax axes = attribute; ReduceSum axes = input.
- diagonal cone signs differ per side: up-left/down-right ride D1=r-c
  const, up-right/down-left ride D2=r+c const. Derive from the
  extreme opening cell + outward step.

## Hidden-set assumptions
- Exactly one box of one color C with exactly one wall gap; opening
  cleanly on one side (argmax breaks any tie top>bot>left>right).
  Beam width = opening width; cone from the opening's extreme cells.
  Holds on all 266 local examples (5x5..10x10).

<!-- padswap-note -->
## padswap (9057->8257) [claude-derive 2026-06-17]
Tail was Pad(vp[1,1,N,N])->vp30; Equal(vp30,pal)->output. Reordered to Equal(vp,pal)->[1,10,N,N] bool; Pad->output(free), dropping the 30x30 padded value plane. See work/notes/findings.md 'padswap'.

## U8-DEMOTE of value/paint planes (claude-derive) — 8257 -> 8056, +0.0246. 266/266.
t14=Cast(t13 f32 reader) value plane (colors+1, ints 1..10) and t154=Where(t153,5,t14) painted result
both demoted f16->u8. Transitive consumers all u8-safe: t14->ReduceMax (u8 OK, verified) / Equal x2 /
Where; t154->Equal([1..10] palette). Consts i4(=1),i6(=5),i3(palette) recast u8. -200B (two 10x10
planes 200->100). The f16 products t49/t54/t56/t58/t60 LEFT f16: they feed ReduceSum (gap-count for
open-side ArgMax) = u8-unsafe. 40 bool 10x10 ray/cone masks (4000B) are the floor — algorithmic.
