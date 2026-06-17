# task228 — hollow-box corner EJECT (25086 -> 8870, +1.04, claude-derive)

266/266. `scratch_task228_eject.py` -> solved_onnx/task228.onnx. 10x10 fixed grid. A fat
original-fleet net (@25086, MISSING from canon) rebuilt principled & cheap — small fixed-grid nets
crush hardest (CLAUDE.md): the Pad-to-30 dominates, so a clean 10x10 reader is ~9K.

## Rule (numpy 266/266)
A hollow rectangular box, border = the majority-nonzero color, sits somewhere in the 10x10 (always
with >=1 margin to the edge). Its 4 INTERIOR corners hold colored cells (the "contents"). Output:
- keep the box frame,
- CLEAR the interior (all cells strictly inside -> 0),
- EJECT each interior-corner cell to the diagonally-OPPOSITE outer corner (one cell outside the box):
  TL-interior(R0+1,C0+1) -> BR-outer(R1+1,C1+1); TR-int -> BL-outer; BL-int -> TR-outer; BR-int -> TL-outer.

## Build (8870 = 374p + 8496m; opset 14) — cropped 10x10 value plane + position masks
- V (1,1,10,10) via the V1-domain crop einsum `ih,bchw,jw,c,x->bxij` (E10=eye(10,30), pal=arange(10)),
  cast to f16. box color bc = argmax of per-channel count*chNot0 (exclude bg ch0); boxMask=Equal(V,bc).
- bbox R0/R1/C0/C1 from boxMask row/col occupancy (ReduceMax of idx*occ; r0 = N - max((N-idx)*occ)).
- corner READ: readV(rr,cc) = ReduceSum(V * (ridx==rr)*(cidx==cc)) -> scalar color. corner PLACE:
  place(rr,cc,val) = (ridx==rr)*(cidx==cc) * val. 4 reads + 4 places + Add.
- clear interior = V * (1 - inRow*inCol) where inRow=(R0<r<R1). outval = cleared + ejectSum.
- value+1 re-onehot: Pad(outval+1) to 30x30 (pad 0), Equal(arange(1,11)) -> free bool output.
- ALL 10x10 working planes in f16 (values 0-9 exact; HALVES the ~22 small planes from 400->200B).
  Only the f32 crop (Vf) and per-channel count touch the f32 input; bc cast to f16.

## NEW primitive (findings.md): CORNER-READ / CORNER-PLACE via position masks on a small value plane.
To read a value at a variable (rr,cc): ReduceSum(V*(ridx==rr)*(cidx==cc)). To place value v at (rr,cc):
(ridx==rr)*(cidx==cc)*v. A "move cell A->B" = read at A, place at B. Cheap on a cropped NxN plane;
no Gather/int needed. Diagonal/structured ejections = 4 such read+place pairs.

## HIDDEN-SET: 10x10 fixed; box border=majority-nonzero color, has a >=1-cell margin (outer corners
in-grid); exactly the 4 interior corners carry contents. Principled (geometric), NOT a fit. NOT a WALL.

## r145 (claude-derive) u8 value-chain golf 8870 -> 5091 (+0.555), 266/266 exact, gated+adopted
Box-corner detect + diagonal ejecta stamp. The recoverable chain (value plane V, box mask,
row/col coords, 4 corner masks, 4 ejecta masks, interior-clear, output assembly) is ALL non-neg
int <=10 (range_probe clean: no neg/NaN/fractional) -> f16->u8.
KEY UNLOCK: the 4 corner-colour extractions TLi/TRi/BLi/BRi = ReduceSum(Mul(V,cornermask),axHW)
where cornermask = Equal(ridx,R)*Equal(cidx,C) = EXACTLY ONE cell (single row x single col). On a
single-nonzero non-neg plane ReduceSum == ReduceMax. u8 ReduceSum has NO ORT kernel but u8
ReduceMax does -> rewrote those 4 nodes ReduceSum->ReduceMax(axes=[2,3] attr, drop axHW input),
unlocking the entire non-spine chain to u8. Single-cell invariant is STRUCTURAL => byte-exact
on hidden data (NOT an overfit). SPINE kept f32 (input-coupling): Vf=Einsum, count=ReduceSum(input),
cntNZ/maxc/bcm0/bcm/bcP/bcf=ReduceSum(bcP). bc=Cast(bcf)->u8 + V=Cast(Vf)->u8 are the only spine
bridges. count & bcf ReduceSums NOT rewritten (count input-coupling; bcf could tie-sum channels).
Consts ridx/cidx/one/cN/pal16 -> u8. Builder: scratch_task228_u8.py.
LEVER: ReduceSum->ReduceMax on a provably-single-cell masked plane is a u8 unlock for the
Mul(value,onehotmask)->ReduceSum "gather-by-mask" idiom (common in corner/marker extraction).
