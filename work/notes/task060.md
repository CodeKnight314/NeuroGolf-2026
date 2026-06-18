# task060 — split-fill row with center 5 (cost 5581 -> 3380, +0.50) [claude-derive]

Rule (verified 265/265): fixed 5x11. One row carries two endpoint colors (col0 = left, col10 =
right). Output fills that row: cols 0-4 = left color, col 5 = 5, cols 6-10 = right color. All
other rows stay empty.

## Construction (N=5x11 — non-square crop: EH=eye[:5], EW=eye[:11])
- V crop (1,1,5,11) -> Vh. left=Gather col0, right=Gather col10 (each (1,1,5,1)).
- rowactive = Greater(left+right, 0) (1,1,5,1). fill = left*leftM + right*rightM + mid5, where
  leftM/rightM/mid5 are constant column masks (cols0-4 / cols6-10 / a single 5 at col5). outV =
  rowactive * fill (zeros the inactive rows). value+1, Pad to 30, Equal(palp1).

cost 3380 (params 545, memory 2835) — tiny 5x11 plane; the 1800B Pad dominates. The crop-Einsum
uses TWO different eye crops (EH for the 5 rows, EW for the 11 cols) since the grid is non-square.

## Hidden-set assumptions
Fixed 5x11; one active row with both endpoint colors; center column (index 5) always painted 5;
left/right halves split at the center. arc-gen covers the active row position and endpoint colors.

## Reusable: NON-SQUARE CROP-EINSUM. For a HxW grid with H!=W, use "nkij,ck,pi,qj->ncpq" with
pi=eye[:H] and qj=eye[:W] (two different crop matrices) -> a (1,1,H,W) value plane. Combine with
constant column/row band masks (leftM/rightM/mid) for any "fill a line in a fixed striped pattern"
rule; multiply by a row/col-active flag to restrict to the live line. (Split-fill sibling of
task045's single-color row fill.)

## u8 value-chain golf (claude-derive, r144-pending). scratch_u8_einsum_batch.py
Einsum value-plane family: V=Einsum(input) f32 locked -> Cast f16 -> select/arith value chain
(non-neg ints, range-probe verified) -> u8. See scratch for per-task zone split (342: ArgMax
occupancy+coord stay f16, SPLIT one16; 40: ReduceSum count chain stays f32). Pure dtype golf.

<!-- padswap-note -->
## padswap (2075->1725) [claude-derive 2026-06-17]
Tail was Pad(vp[1,1,N,N])->vp30; Equal(vp30,pal)->output. Reordered to Equal(vp,pal)->[1,10,N,N] bool; Pad->output(free), dropping the 30x30 padded value plane. See work/notes/findings.md 'padswap'.

## tick81 ALGEBRAIC-FOLD (+1 into palette) — claude-derive 1725→1669 (+0.033), 265/265 exact, gated+adopted
Tail was Mul(raf,fill)→outV (u8 color 0..9); Add(outV,one16=1)→Vp1 (1..10); Equal(Vp1,palp1=[1..10])→Pad.
The +1 just shifts color into the [1..10] palette. FOLD: Equal(outV, [0..9]) directly (palette −1), drop
Add+one16+Vp1 (55B). Empty cell outV=0 → color0 either way. Exact/hidden-safe.
