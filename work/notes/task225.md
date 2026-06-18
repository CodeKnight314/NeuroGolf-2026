# task225 — point-reflect-explode a 2x2 block (cost 10190 -> 3260, +1.14) [claude-derive]

Rule (verified 265/265): fixed 6x6. A solid 2x2 color block (cells a=TL, b=TR, c=BL, d=BR) at
top-left (p,q). Output keeps the block AND adds four 2x2 "exploded" copies at the diagonal corners,
each filled with the DIAGONALLY-OPPOSITE cell's color (a point reflection of the block through its
own center, scaled out by 2):
  BR-outer at (p+2,q+2) = a    TL-outer at (p-2,q-2) = d
  TR-outer at (p-2,q+2) = c    BL-outer at (p+2,q-2) = b
All clipped to the grid (corners near an edge are partially or fully cut).

## Construction (N=6 — smallest grid seen so far; spatial planes are 36 elts = 72B f16)
- V-plane crop; (p,q) = ArgMax of row/col nonzero occupancy (first nonzero row/col = block top-left).
- a,b,c,d: vtop = ReduceMax(V*Eq(row,p) over rows) = the block's top row vector; vbot likewise.
  Then a=ReduceMax(vtop*Eq(col,q)), b=...Eq(col,q+1), c/d from vbot. Four scalars.
- outer blocks via row-band x col-band outer products: rTop=(p-2<=r<=p-1) [GE & LE], rBot=(p+2<=r<=
  p+3), cLeft=(q-2<=c<=q-1), cRight=(q+2<=c<=q+3). Bands built from GE/LE against iota in [0,6) so
  off-grid bands (e.g. p<2 -> p-2 negative) auto-clip to empty. topBand = d*cLeft + c*cRight,
  botBand = b*cLeft + a*cRight; outer = rTop(x)topBand + rBot(x)botBand.
- outV = V + outer (the block and the four outer blocks have DISJOINT supports — offsets of +-2
  never overlap the block at {p,p+1} nor each other, so a plain Add is exact). value+1, Pad, Equal.

cost 3260 (params 224, memory 3036); the 1800B Pad-to-30 is most of it, the 6x6 logic is nearly
free. A 30x30 net on a 6x6 grid is the single biggest crop multiplier seen — +1.14 on a "complex"
recolor-place rule purely from working at true size.

## Hidden-set assumptions
Fixed 6x6; exactly one solid 2x2 block, 4 nonzero cells (held 265/265); explode offset always +-2
(one empty ring between block and outer copies); outer copies point-reflect the colors. arc-gen
covers block position (including edge-clipped outer copies).

## Reusable: place a scalar-colored RECTANGLE at a data-computed position via row-band x col-band
outer products (GE&LE vs iota). Bands auto-clip off-grid for free (no Clip/Min needed) because iota
is bounded [0,N). Same pattern as task342's single-cell placement, generalized to 2x2 blocks.

## u8 three-zone dtype golf (3260 -> 1949, +0.515, claude-derive, r144-pending). 265/265. scratch_task225_u8.py
THREE zones bridged only by bool: (A) occupancy nz/nzf/rocc/cocc KEEP f16 (feed ArgMax, no u8
ArgMax kernel); (B) coordinate pf/qf + pm*/pp*/qm*/qp* KEEP f16 (Sub goes negative -> signed);
(C) value plane Vh + all Mul/ReduceMax/Add bands + mask casts -> u8 (range-probe: non-neg ints
<=10, value chain has NO Sub). THRESHOLD half16=0.5->u8 0; SPLIT one16: f16 coord + one16u8 value.

## tick81+tick59 DOUBLE (fold + bool-pad) — claude-derive 1949→1372 (+0.351), 265/265 exact, gated+adopted
Tail was Add(outV,one16u8=1)→Vp1; Pad(Vp1,[..24,24])→padded(1,1,30,30)u8=900B; Equal(padded,[1..10])→out.
outV only 6x6 (HW=36). Combined: (1) fold +1 into palette → Equal(outV,[0..9]); (2) move Equal BEFORE
Pad (bool-pad) → onehot(1,10,6,6) bool 360B, then Pad bool (const False) → output. Eliminates the 900B
padded plane. Background: in-grid outV=0→color0 (palette[0]=0); out-of-grid = pad False = all-False
(matches old padded-value-0→Equal[1..10]→all-False). KEY: fold-into-palette ALONE breaks a value-plane
net (padded 0 → Equal[0..9] lights ch0 in out-of-grid); it's only safe COMBINED with bool-pad (Equal
before pad, so background never goes through Equal). Bool-pad crossover: onehot(HW*10 bool) < padded
plane (900 u8) ⟺ HW<90 (K≤9).
