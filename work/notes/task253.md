# task253 — L-tromino corner assembly (cost 5506 -> 3642, +0.41) [claude-derive]
# (history: 48269 -> 5506 was +2.17; this pass +0.41 more)

Rule (verified 265/265): four L-trominoes (2x2 minus one corner), each a distinct color, on a
13x13 grid. Output 4x4 = the four pieces assembled into a RING so each piece's MISSING corner
faces the center (central 2x2 = hole). So `output[r,c] = Q[r//2, c//2] * ringmask`, where
ringmask = 4x4 ones with center 2x2 = 0, and Q[qr,qc] = color of the piece whose missing corner
is (1-qr, 1-qc) (i.e. each piece in the corner OPPOSITE its empty bbox cell). Purely SHAPE-based —
an input-position (centroid quadrant) rule fails 1/265.

## THIS construction (3642): algebraic Q-map (no per-piece slicing)
- Per-color presence from F32 counts (skip the f16 count cast): `rcf=Einsum('ncrw,pr->ncp',input,E13)`
  (1,10,13); `prc=Cast(rcf>0)`; col analog `ccf/pcc`.
- Centroid sums DIRECTLY (no count-weighted plane): `sumr=Einsum('ncrw,r->nc',input,iotaRow)`,
  `sumc=Einsum('ncrw,w->nc',...)`.
- Quadrant per color: a piece's bbox is exactly 2 rows tall so r1=r0+1 => r0+r1 = 2*r1-1, giving
  `qr = 2*sumr > 6*r1 - 3` where `r1 = ReduceMax(iota13*prc)` (max nonzero row). NO min / no masking.
- `Q = Einsum('nc,ncr,ncs->nrs', colorval*present, onehot(qr), onehot(qc))` (1,2,2) — scatters each
  color into its quadrant. present = ReduceMax(prc).
- `Qup = Einsum('Rr,nrs,Cs->nRC', U42, Q, U42)` upsamples 2->4; `Vout = Qup*ring`; one-hot Equal
  -> (1,10,4,4) bool; bool-Pad 4->30 to output.

cost 3642 (params 498, mem 3144). Floor ~ the base (1,10,13) planes: rcf/ccf F32 (520 each), prc/pcc
f16 + r1m/c1m (260 each). The per-color reductions are the irreducible cost.

## PRIOR construction (5506, +2.17 pass): per-piece dynamic slice/pad — kept for the tricks
4x per-piece pipeline, all (1,1,*,*) tiny: rank present colors with CumSum(presence,axis=1), piece
p one-hot = Equal(cs,p) & present (the And matters — absent channels repeat cs); ch/r0/c0 by masked
ReduceSum; crop = dynamic 3-axis Slice [ch,r0,c0] ext (1,2,2) = 16 BYTES/piece; empty-corner from
sums `top=4-2*rowsum0, left=4-2*colsum0` (rowsum0 in {1,2}); placement = Pad with DYNAMIC pads
(Concat of cast scalars); Mul by color, Add the 4 planes. 63 params but (1,10,30,1)+(1,10,1,30)
profile tensors were ~85% of cost. My algebraic Q-map avoids those profiles -> 3642 < 5506.

## Reusable primitives
- ALGEBRAIC QUADRANT FROM CENTROID: for a fixed-size sub-shape, the half it leans to =
  `2*sum(idx*count) > k*(sum of bbox extent indices)`; when bbox height is a known constant the
  min index folds out (r0 = r1 - (h-1)), so you only need ReduceMax(iota*presence), no masked-min.
- SCATTER-BY-ATTRIBUTE into a small grid: `Einsum('nc,ncr,ncs->nrs', value, onehot(rowattr),
  onehot(colattr))` places each item's value at (rowattr,colattr) — a label-map build with no Scatter.
- dynamic 3-axis Slice [ch,r0,c0] reads a piece's bbox in ~16 bytes (prior pass) — cheapest crop
  when the position is data-dependent and you only need one small window.

## Hidden-set assumptions
Always 13x13 -> 4x4, exactly 4 L-trominoes in distinct colors with 4 distinct missing corners
(one per quadrant), assembling to a complete ring. Held 265/265.

## r173 WIN — general u8-conversion sweep: 3642 -> 2976 (+gain, claude-derive). 266/266 exact.
`/tmp/u8_convert.py 253` -> dtype-only replica: value/mask/coord planes (range_probe u8-safe, non-neg int <=255) cast to u8, float-only locks (MatMul/Einsum/ReduceSum/Conv/Div/Mod/TopK) kept float, boundary Casts auto-inserted, dual-role consts split. Found by the full u8_convert sweep (scan_dtype heuristic had missed it).

<!-- team-merge-note -->
## team-merge adoption (2026-06-16): cost 2976→1677 (+0.574 pts)
Adopted byte-exact net from `submission-from-team/` (local train+test+arc-gen exact; opset 12).
- ops: Castx7, Mulx4, Equalx3, Einsumx2, ReduceSumx2, Modx2, Reshapex2, Subx2, Concatx2, Gatherx2
- working mem by dtype: f32:1016B, i32:224B, bool:190B, u8:160B
- dominant tensor: oh4u [1, 10, 4, 4] u8 (160B)
- optimization landed on: low-precision u8 planes; works on ~1x1 crop, Pad to 30 (output-free); Einsum/Conv value-plane collapse; reduction-based feature extraction

<!-- claude-derive 2026-06-16 -->
## fp16 demote (2026-06-16): via demote_v2.py
Mechanical f32→f16 demote with pinned-f32 island (couplers reading input + no-f16-kernel ops),
boundary casts auto-inserted; byte-exact under scorer DISABLE_ALL.
