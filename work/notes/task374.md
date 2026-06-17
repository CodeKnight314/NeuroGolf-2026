# task374 — recolor 3 line-bars by length rank (cost 13041 -> 5719, +0.82) [claude-derive]

Rule (verified 267/267): fixed 10x10, exactly 3 color-5 **bars** (1-wide axis-aligned line
segments, lengths 2..~9, always 3 DISTINCT lengths) on 0 bg. Recolor each bar by its length RANK:
longest -> 1, middle -> 4, shortest -> 2. Output {0,1,2,4}, same 10x10 grid (NOT a reduction).

## The measurement trick (the whole task)
A bar's length is its **run length**, NOT the row/col sum: a perpendicular bar crossing the same
row or column double-counts (e.g. a vertical bar at col 0 sharing row 7 with a horizontal bar
inflates rowsum[7]). Fix = split 5-cells by direction and sum only same-direction cells:
- `vert`  = five AND has up/down 5-neighbor (Conv with 3x1 kernel [[1],[0],[1]], `>0.5`).
- `horiz` = five - vert. Every 5-cell has exactly ONE direction (min bar len 2, never an L-bend,
  verified) so this is exact and needs only ONE Conv.
- `colL[j] = sum_i vert[i,j]` (Einsum 'nchw->ncw'); `rowL[i] = sum_j horiz[i,j]` ('nchw->nch').
- `Lfield = vert*colL[bcast] + horiz*rowL[bcast]` -> per-cell true bar length, 0 at bg.

## Rank without sort
3 distinct lengths => maxL/minL pick the longest/shortest, the remaining bar is the middle.
- `maxL = ReduceMax(Lfield)`.
- `minL = ReduceMin(Concat(colL,rowL) + BIG*(<0.5))` — taken on the tiny (1,1,20) length VECTORS,
  not the full plane (the nonzero entries ARE the 3 bar lengths; penalize the zero/no-bar entries).
- `Vout = 4*five - 3*[L==maxL] - 2*[L==minL]` => 1 longest / 2 shortest / 4 middle / 0 bg.
- Re-one-hot: `Vp1=Vout+1`, Cast uint8, Pad 10->30 (value 0 -> out-of-grid all-zero), Equal vs [1..10].

cost 5719 (params 356, memory 5366): ~20 small (1,1,10,10) f16 planes (200B each) + 900B uint8 pad
dominate. Floor ~ pad(900) + the essential masks/length/arith planes.

## Reusable: DIRECTION-MASKED RUN LENGTH for 1-wide axis bars. Split cells into vert/horiz by a
single 3x1 neighbor-Conv (horiz=five-vert when min length>=2), then per-axis Einsum sum gives the
true segment length immune to perpendicular crossings. Pairs with RANK-BY-DISTINCT-LENGTH
(max/min pick extremes, remainder is the middle) for any "recolor segments by size order" task.

## Hidden-set assumptions
Exactly 3 bars, all distinct lengths, min length >= 2, straight 1-wide segments, bg 0 (held
267/267). If hidden has a length-1 (isolated) bar it would be neither vert nor horiz (Lfield=0);
if two bars tie in length the max/min/middle split degenerates. Both unseen in 267 examples.

## r151 u8 partial golf (claude-derive) — 5719 -> ~5019 (+0.11)
LOCKS: five3=Einsum(input) f32; five Conv-locked (vcnt=Conv(five,Kv)); vert/horiz Einsum-locked
(csum/rsum=Einsum); L/maxL/minL chain f16. RECOVERS u8 (final value assembly): isMx/isMn=Equal BOOL
decouple -> mxf/mnf=Cast(bool->u8); v0=Mul(fiveu,four) [fiveu=Cast(five->u8) split, five Conv-locked];
v1=Mul(mxf,three); v2=Mul(mnf,two); v3=Sub; Vout=Sub; Vp1=Add(.,one) -> dropped Vu cast, Pad reads
Vp1. consts four/three/two/one u8-exclusive (recolor); hf/big stay f16. 267/267. output BOOL.
