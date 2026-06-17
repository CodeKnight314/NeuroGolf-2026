# task342 — quadrant pixels collapse into the 8-block (cost 11613 -> 4802, +0.88) [claude-derive]

Rule (verified 266/266): fixed 10x10. A solid 2x2 block of color 8 (position varies, top-left
ranges (2,2)..(7,7)) plus exactly 4 scattered single pixels, one in each diagonal quadrant relative
to the block. Output = a 2x2 block at the SAME location as the 8-block, each corner colored by its
quadrant's pixel: TL<-upper-left pixel, TR<-upper-right, BL<-lower-left, BR<-lower-right. All else
cleared (the 8-block and the scattered pixels disappear into the recolored 2x2).

## Construction (N=10)
- V-plane crop; eight = Equal(V,8). Block top-left (R,C): erow = ReduceMax(eight over cols),
  ecol = ReduceMax over rows; R = ArgMax(erow) (first 1 = top row), C = ArgMax(ecol). R1=R+1, C1=C+1.
- Quadrant colors with TWO masked planes + 1-D reduces (cheap):
  cL = (col<C), cR = (col>C+1); leftV[r] = ReduceMax(V*cL over cols), rightV[r] = ReduceMax(V*cR).
  These exclude the block's own columns C,C+1. Then rT=(row<R), rB=(row>R+1):
  UL = ReduceMax(leftV*rT), DL = ReduceMax(leftV*rB), UR = ReduceMax(rightV*rT), DR = ...(rightV*rB).
- Place at the 2x2 via outer products: topRow = UL*Eq(c,C) + UR*Eq(c,C1) (1,1,1,N);
  botRow = DL*Eq(c,C) + DR*Eq(c,C1); outV = Eq(r,R)*topRow + Eq(r,R1)*botRow (broadcast (N,1)x(1,N)).
- value+1 collapse (outV+1), Pad to 30, Equal(palp1) -> output.

cost 4802 (params 350, memory 4452); 1800B Pad + a handful of (1,1,10,10) f16 planes + many tiny
(1,1,N,1)/(1,1,1,N) vectors. +0.88.

## Hidden-set assumptions
Fixed 10x10; block always color 8, solid 2x2; exactly 4 scattered pixels, one strictly inside each
diagonal quadrant (never sharing the block's rows/cols — held 266/266); pixels never color 8.
arc-gen covers block position across (2,2)..(7,7) and the 4 colors.

## Reusable: COLUMN-GROUP / ROW-GROUP 1-D REDUCE to read isolated cells per region cheaply — mask V
to a column band, ReduceMax over cols -> per-row value vector, then ReduceMax over a row band ->
the scalar in that 2-D region. Two (1,1,N,N) planes give all four quadrant scalars (vs 4-8 planes
of full 2-D quadrant masking). Place scalars on a grid via Eq(iota,pos) outer products.

## u8 value-chain golf (claude-derive, r144-pending). scratch_u8_einsum_batch.py
Einsum value-plane family: V=Einsum(input) f32 locked -> Cast f16 -> select/arith value chain
(non-neg ints, range-probe verified) -> u8. See scratch for per-task zone split (342: ArgMax
occupancy+coord stay f16, SPLIT one16; 40: ReduceSum count chain stays f32). Pure dtype golf.
