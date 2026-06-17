# task013 — periodic 2-color stripe fill from 2 edge seeds (@20837 -> 9364, +0.80, claude-derive)

VARIABLE size (H,W in ~6..30, non-square). Exactly TWO single-cell seeds, both on the grid
BOUNDARY. Output same size, fills the whole grid with two interleaved parallel stripe-lines.
Rule VERIFIED 267/267 (probe in session); ONNX 267/267 (scratch_task013_stripes.py -> solved_onnx/
task013.onnx). The 2 prior "dry" passes were OpenRouter 402
payment errors (FALSE dryness, same trap as task075) → effectively VIRGIN.

## Rule (267/267)
Two seeds at distinct cells, each on an edge. They define two parallel stripe lines:
- Both seeds on LEFT/RIGHT edges (cols {0,W-1}) -> HORIZONTAL stripes (output col-uniform),
  lines repeat DOWNWARD along rows, period = 2*|Δrow|.
- Both seeds on TOP/BOTTOM edges (rows {0,H-1}) -> VERTICAL stripes (output row-uniform),
  lines repeat RIGHTWARD along cols, period = 2*|Δcol|.
(Data: 125 LR, 142 TB, 0 ambiguous-corner, 0 neither — the two classes are exclusive.)
Along the repeat axis with first(smaller-index) seed at position p0 (color vA) and other at
p0+d (color vB): cell at offset rel=x-p0 is lit iff rel>=0 AND rel%d==0; color = vA if
(rel/d) even else vB; else background 0. Fill runs from p0 to the far edge (masked by grid).

## Orientation detector (no edge indexing needed): isTB (vertical) <=> NO seed is on an
interior row. interiorRowSeed = Σ_r (rowProfile[r]!=0)·(1<=r<=H-2); ==0 -> TB, else LR.
(rowProfile[r]=Σ_c value; H from colCount.) Verified equivalent to edge membership 267/267.

## Build plan — EVERYTHING 1-D except the final output plane
- colProfile=Einsum('bchw,c->bw'), rowProfile=Einsum('bchw,c->bh') (1-D impulse profiles).
- colCount=Einsum('bchw->bw'), rowCount=Einsum('bchw->bh') -> H=max(colCount), grid bounds,
  colInGrid/rowInGrid 1-D masks.
- genpat(prof,iota): from a 1-D impulse profile compute the periodic stripe pattern (1-D):
  c1=ReduceMin(iota·mask+BIG·!mask), c2=ReduceMax(iota·mask), d=c2-c1, vA/vB via Equal(iota,c)
  ·prof sum; rel=iota-c1; lit=(rel>=0)&(Floor(rel/d)·d==rel); even=1-(m-2·Floor(m/2)); pattern
  =lit·(vB+(vA-vB)·even). Run for BOTH col and row profiles (same code).
- combine (transpose-unified, no Where): pm99=(isTB·colPattern-99)+(1-isTB)·rowPattern  (the
  ONLY broadcast to 30x30); IGf=colInGrid·rowInGrid; outValSent=IGf·pm99+99; output=Equal(
  outValSent,pal 0..9). Off-grid=99 matches no channel -> free bool output; in-grid bg 0->ch0.
- f16 throughout pattern math (all ints <2048 exact in f16; Floor/Div exact for these).

## REALIZED BUILD (9364 = 96p + 9268m): 3 opts over the naive build (12471->9364)
1. UNIFIED PATTERN: select unifProf=isTB·colProf+(1-isTB)·rowProf(reshaped to col axis) BEFORE
   genpat, run the 1-D periodic-stripe code ONCE, place via Reshape (uPR) + isTB select. (Also
   removes the d=0 NaN case that the two-pattern build hit on single-impulse discarded profiles.)
2. d_safe=d+(d==0) inside genpat (belt-and-suspenders against 0·NaN leak through the select).
3. SENTINEL-FREE re-onehot: igpm=IGf·(pattern-99), Equal vs palette-99=[-99..-90]; off-grid 0
   matches nothing, drops the +99 plane. Only 3 named 30x30 planes: pm99, IGf, igpm.

## u8 ramp-shift + Where-sentinel (r147): 9364 -> 6544 (+0.358, claude-derive)
The 3 big [1,1,30,30] planes (pm99/igpm/IGf, 5400B f16) were the whole cost. pm99 = color-99
(NEGATIVE -99 sentinel so out-of-grid igpm=IGf*pm99=0 dodges palM99=[-99..-90]) blocked u8.
FIX (r136 ramp-shift + sentinel redesign): drop the -99 (pm99 -> color 0..9 u8), replace the f16
mult-mask with IG_bool=And(colInb,rowInb) [bool 900B] and igpm=Where(IG_bool,pm99,255) [u8 900B],
pal->[0..9] u8. Cast boundary at term1/term2 (already 0..9); the negative/fractional parity chain
(u_dAB[-8,8], u_q fractional Div/Floor) stays f16 upstream UNTOUCHED -> byte-exact 267/267.
Dropped dead colInf/rowInf/IGf/t1m99/c99. builder scratch_task013_u8.py.
