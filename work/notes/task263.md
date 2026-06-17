# task263 — odd-one-out among tiled 3x3 shapes (cost 3676 -> 2046, +0.59) [claude-derive]

Rule (verified 267/267, train+test+arc-gen): the input is N copies (N in 3..5) of ONE 3x3
binary shape, each copy in a distinct color, laid out in a single line — horizontal (3 x 3N)
or vertical (3N x 3). Exactly ONE copy has a DIFFERENT binary mask (the odd-one-out). Output =
that odd 3x3 block, exactly as it appears (its color + its pattern). Output is always 3x3.

## Construction (value space, REDUCTION -> Pad one-hot straight to output = free)
- Extract up to 5 blocks for BOTH orientations with one fused Einsum each (crop+gather+colormap):
  `Bh = Einsum('ncrw,c,ir,Kjw->nKij', input, colorval, E3, G53)`  (horizontal: block K = cols [3K,3K+3))
  `Bv = Einsum('ncrw,c,Kir,jw->nKij', input, colorval, G53, E3)`  (vertical:   block K = rows [3K,3K+3))
  where `colorval=arange(10)`, `E3=eye(30)[:3]` (3,30), `G53[K,a,x]=1 iff x==3K+a` (5,3,30).
  Both reuse the SAME two matrices (E3, G53) — only the index roles swap. Fusing colorval into
  the extraction means NO 10-channel small plane is ever materialized (this is the memory win).
- Orientation by a cheap input scan (NO extent matrices): `r3=Einsum('ncrw,r->n',input,m3)`,
  `c3=Einsum('ncrw,w->n',input,m3)` with `m3[x]=1 iff x>=3`. Horizontal has 0 content in rows>=3,
  vertical has 0 in cols>=3, so `ishoriz = c3 > r3`. Select `B = Bv + ishoriz*(Bh-Bv)`.
- `mask=(B>0)` (1,5,3,3). Per-cell majority over REAL blocks: `sumcell=ReduceSum_k(mask)`,
  `countreal=ReduceSum_k(bcc>0)`, `maj = 2*sumcell > countreal` — empty blocks (k>=N) have
  mask all-0 and bcc=0 so they neither vote nor count.
- odd = block with max L1 distance to maj, computed algebraically to AVOID a (1,5,3,3) diff/abs:
  `dist = bcc + sum(maj) - 2*ReduceSum_ij(mask*maj)`. Common blocks have dist 0, empties get
  dist=sum(maj) but are killed by `*realf`, only the odd is positive. `oddoh=Equal(scores,max)`.
- `Vout = Einsum('nKij,nK->nij', B, oddoh)` picks the odd block.
- Tail: `Voh=Equal(Vout, arange10)` -> (1,10,3,3) uint8, `Pad` 3->30 straight to `output` (free).

cost 2046 (params 613, mem 1433). Floor is ~the two F32 einsum outputs (1,5,3,3)=360B + the
handful of (1,5,3,3) f16 logic planes. No 30x30 plane anywhere.

## Reusable primitives
- ODD-ONE-OUT AMONG TILED SHAPES: extract the K candidate blocks (fused crop+gather Einsum),
  take the per-cell majority mask over the REAL blocks (weight by has-content so padding blocks
  don't vote), pick max-L1-distance block. Use the L1 algebra `|a|+|b|-2*(a.b)` for 0/1 masks to
  avoid a full-size diff/abs tensor.
- ORIENTATION WITHOUT EXTENT: `Einsum('ncrw,r->n', input, m3)` with `m3=index>=k` counts in-grid
  cells past row/col k (every in-grid cell has exactly one channel=1). Horizontal-vs-vertical with
  two scalar einsums, no eye/iota crop matrices.
- DUAL-ORIENTATION EXTRACT then SELECT: build both layouts, the wrong one captures only 1 real
  block; select with a scalar gate `B = Bv + ish*(Bh-Bv)` (one Sub + one Mul, no two masked muls).

## Why not the cheaper-params reshape trick (prior pass, 68 params @ 3680)
A previous +0.68 pass got params to 68 by treating block contiguity as a FREE gather: crop the
plane to (3,15) then ONE Reshape (1,1,3,5,3) yields the 5 panels (5-D elementwise ops work in ORT),
and Slice (int64 starts/ends, ~8 params) does the crop instead of an eye-matrix. Clever, but it
needs a (3,15)/(15,3) crop which costs the SAME ~450 as the G53 gather, AND it materialized a 15x15
ch0 plane + a conditional Transpose-normalize, so memory was ~3600. Net 3680 > my 2046: trading the
gather params for a big plane loses. Keep the fused-Einsum (no big plane) approach.

## Hidden-set assumptions
N in {3,4,5}, exactly one odd block, blocks contiguous (no gaps) and 3x3, single line layout,
output always 3x3 (held 267/267). A 2-block input (no majority) or gapped layout would break it,
but none appear in train+test+arc-gen.
