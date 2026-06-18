# task304 — dominant-color self-fractal (cost 10279 -> 3155, +1.18) [claude-derive]

Rule (verified 266/266): fixed 3x3 input -> 9x9 output. M = the most frequent (nonzero) color.
Output is a 3x3 grid of 3x3 blocks; block (a,b) is a full copy of the input iff input[a,b]==M,
else empty. I.e. out = Kron(mask, input), mask = (input==M). Classic ARC self-fractal keyed on the
dominant color.

## Construction (3x3 -> 9x9; tiny grids, the Pad-to-30 dominates cost)
- dominant indicator: count[k] = ReduceSum(input over spatial); push index 0 to -inf (Sub a
  [1000,0,..] constant) so background can't win; maxc = ReduceMax(count over channels); ind =
  Equal(count, maxc) -> 1 only on the dominant channel. Reshape to (1,10).
- mask3 = crop-Einsum "nkij,ck,pi,qj->ncpq" with weight=ind (E3=eye(30)[:3]) -> (1,1,3,3), the
  dominant-color cell mask. V3 = same crop-Einsum with weight=arange(0..9) -> the value plane.
- Kron: out = Einsum("ncab,ncij->ncaibj", mask3, V3) -> (1,1,3,3,3,3); Reshape to (1,1,9,9). The
  reshape merges (a,i)->row=3a+i and (b,j)->col=3b+j exactly (row-major), so block (a,b) carries
  V3 scaled by mask3[a,b]. value+1, Pad to 30, Equal(palp1).

cost 3155 (params 137, memory 3018) — the 1800B Pad + a couple of 81-elt planes. +1.18: a small
fixed grid (3x3->9x9) on a 30x30 frame is a huge crop multiplier regardless of the rule.

## Hidden-set assumptions
Fixed 3x3 in / 9x9 out; a unique most-frequent nonzero color (no tie — Equal(count,max) would mark
two colors if tied; held 266/266); self-fractal keyed on that color. arc-gen covers color/layout.

## Reusable: SELF-FRACTAL / KRON via Einsum("ncab,ncij->ncaibj", maskKxK, tileKxK) + Reshape to
(NK,NK) — places the tile at each block where mask is set; the row-major reshape gives 3a+i / 3b+j
for free. Dominant-color (or any "most/least frequent") selection: ReduceSum-count -> ReduceMax ->
Equal, with index 0 pushed out of range to ignore background. (Companion to task217's fractal-Kron.)

## r145 (claude-derive) u8 value-tail golf 3155 -> 2093 (+0.41), 266/266 exact, gated+adopted
9x9 dominant-non-bg-colour extract. SPINE f32 (input-coupling): count=ReduceSum(input), cadj=
Sub(count,big0=[1000,0..]) [the -1000 my prior note flagged = bg-colour-0 DESELECT, on the COUNT
spine NOT the value plane], maxc/ind, mask3/V3/out6=Einsum(input,...), out9=Reshape. Value tail
out9h=Cast(out9 f32->u8) DIRECT (einsum value exact int 0-9, byte-exact verified) -> Vp1=Add(+1) ->
padded=Pad(1800B!) -> Equal(palp1). u8: out9h/Vp1/padded + one16/palp1->u8. padded 1800->900 is the
prize. PRIOR NOTE CORRECTION: the -1000 sentinel does NOT lock the value plane (it's on count);
the value tail is a clean u8 win. Direct f32->u8 OK here (einsum of {0,1}mask x value = exact int).

## r158 (claude-derive) f32->f16 value-chain golf 2093 -> 1805 (+0.148), 266/266 exact, gated+adopted
The u8 tail was already mined (r145). Remaining f32 mass = out6=Einsum(mask3,V3) outer-product (324B)
+ out9=Reshape(out6) (324B), both vals <=9 int -> f16-EXACT. The Einsum LOCK is only on the SMALL
36B mask3/V3 = Einsum(input,..) input-coupling operands; cast THOSE (cheap, 36B each) so
out6=Einsum(mask3_h,V3_h) inherits f16. out9h=Cast(out9_f16->u8) unchanged. Index/count spine
(count/cadj -1000 sentinel/maxc/ind) stays f32 -- off the value path, untouched. No opset bump
(f16 Einsum/Reshape native). Replica (dtype/sentinel-only, byte-exact) -> hidden-set safe.

# task304 — bool-pad tail (value-plane crossover) (1724 -> 1634, +0.054, claude-derive)
Tail was +1-offset value-plane: Vp1 (1,1,9,9) u8 -> Pad to (1,1,30,30) u8 'padded' 900B -> Equal(palp1
[1..10]) -> output. Output grid is 9x9 and 9*9*10=810 < 30*30=900, so tick59 BOOL-PAD wins: Equal at
9x9 -> (1,10,9,9) bool 810B -> Pad bool (default False) -> output free. -90B. 266/266. Right at the
K^2<90 crossover. Remaining floor: out6 f16 (1,1,3,3,3,3) MatMul-locked + small Einsum readers.
