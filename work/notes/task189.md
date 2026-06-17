# task189 — key-recolor of a masked shape (cost 2692 -> 2354, +0.13) [claude-derive]
# (history: 10104 -> 2692 was +1.32; this pass +0.13 more)

Rule (verified 266/266): 9x9 input has an all-8 CROSS (one full row R in {2,6}, one full col
C in {2,6}). It splits the grid into 4 quadrants: a 6x6 MONOCHROME shape (always color 3) in one
corner, a 2x2 multicolor KEY in the opposite corner, two empty quadrants. Output 6x6 = the shape's
binary mask recolored per 3x3 sub-block by the key:  `output[i,j] = (shape[i,j]!=0)*key[i//3,j//3]`.

## Construction (value space, REDUCTION 9->6, bool-Pad one-hot to output = free)
- `V (1,9,9)` value plane via Einsum('ncrw,c,pr,qw->npq', input, colorval, E9, E9). E9=eye(30)[:9].
- Locate cross WITHOUT a separate channel plane: the cross row is the only row that is constant 8,
  so `rowmin=ReduceMin(V, cols)`, `cross_row=Equal(rowmin,8)`, `R=ReduceSum(iota9*cross_row)`; C same.
- Corner offsets from R (2 or 6): `e2r=Equal(R,2)`; shape start `rs=3*e2r`, key start `kr=7*(1-e2r)`
  (cols analogous). Shift-matrices `SR[i,r]=Equal(r, i+rs)` (1,6,9), KR (1,2,9), etc.
- Move shape & extract key with single 3-operand einsums (no 2-step intermediate):
  `shape = Einsum('nir,nrc,njc->nij', SR, (V==3), SC)` (1,6,6);
  `key = Einsum('nar,nrc,nbc->nab', KR, V, KC)` (1,2,2).
- Upsample key to 6x6 by quadrant: `keyup = Einsum('ia,nab,jb->nij', U3, key, U3)`, U3[i,a]=1 iff a==i//3.
- `Vout = shape * keyup`; one-hot Equal -> (1,10,6,6) bool; Pad 6->30 straight to output.

cost 2354 (params 349, mem 2005). My approach trades more params (E9/U3) for less memory than the
prior 2692 net. Near floor: F32 value-plane einsum (324B), f16 V (162), one-hot output (360B), and
the shift matrices are all irreducible with a 9x9 value plane.

## Two viable construction styles for this task (both verified, pick by params-vs-memory)
- THIS (2354): value plane V + shift-matrix crop + einsum key. Memory-light (2005), params 349.
- PRIOR (2692, +1.32 pass): NO value Conv at all — read the 4 key colors as dynamic 3-axis Slices
  off the input dotted with chiota ("cheapest read-one-cell primitive: 40B each"), line positions
  via ArgMax of ch8 row/col sums (line row sum=9, others=1), offsets `pr0=3*[line==2]`,
  `k0=7*[line==6]`, pattern = double-Gather of the ch3 mask, quadrant plane via broadcast-halves
  lerp (Mul/Add, no Where). Memory-heavy (2624) but only 70 params.

## Reusable primitives
- bool Pad-14 writes a bool graph output directly (skip Cast-to-uint8 before Pad) — saves the
  (1,10,K,K) uint8 plane. Standard for every reduction tail now.
- CROSS/FULL-LINE LOCATION: a row that is a constant v>0 is exactly `Equal(ReduceMin(V,cols), v)`
  when every other row contains a 0 — cheaper than channel-count + Equal(.,W).
- READ-ONE-CELL: dynamic 3-axis Slice of input dotted with chiota = a cell's color in ~40B (prior pass).
- DATA-OFFSET CROP-TO-ORIGIN: shift-matrix `S[a,x]=Equal(x, a+off)`, off in {0,k} from one Equal+Mul.
- QUADRANT RECOLOR: `Einsum('ia,nab,jb->nij', U, key, U)` with U[i,a]=1 iff a==i//k upsamples key by k.

## Hidden-set assumptions
Always 9x9 -> 6x6, shape color always 3, cross at row/col in {2,6}, key read in standard orientation.
Held 266/266 over train+test+arc-gen.
