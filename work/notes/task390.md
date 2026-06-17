# task390 — reflect 5s across the nearer box-bar to outside (15840 -> 11297, +0.34) [claude-derive]

Rule (numpy-verified 266/266): a colour-2 box = a rectangle of 2s; colour-5 shapes sit INSIDE.
Output = the box (kept), interior 5s REMOVED, each 5 reflected across the NEARER of the two parallel
bars to the OUTSIDE (distance preserved). Orientation: HORIZONTAL bars (reflect rows) iff
max(per-row count of 2s) >= max(per-col count of 2s) [123 horiz / 143 vert of 266]. Fixed 15x15.
new_row = 2*r_top - r if r nearer top bar else 2*r_bot - r (r_top/r_bot = min/max row containing a 2);
vertical is the same on columns.

## Construction (11297, N=15) — ONE reflection via a unified (transpose) frame
- crop colour-2 and colour-5 planes via channel-select einsums (w2=onehot(2), w5=onehot(5)).
- orientation horiz = ReduceMax(rowcount2) >= ReduceMax(colcount2).
- UNIFY: transpose both planes for vertical (Where(horiz, plane, planeT)) so the bars are always rows.
  -> the row-reflection logic is written ONCE; transpose the result back at the end.
- bars: r_top = (N-1) - ReduceMax(riota*rowhas), r_bot = ReduceMax(iota*rowhas) on the unified 2-plane.
- REFLECTION MATRIX from a CONSTANT a+r table: REF[a,r] = Equal(arsum[a,r], thr[r]) where
  thr[r] = 2*r_top if 2r<=r_top+r_bot (nearer top) else 2*r_bot. (a+r==2*bar <=> a = 2*bar - r.)
  reflU = Einsum('xyar,ncrq->ncaq', REF, fivesU); clamp >0.5 (guards collisions).
- de-unify Where(horiz, reflU, reflU^T); Vcolor = 2*box + 5*out5; +1; uint8 Pad; Equal vs pal_u8.

## Reusable primitive (-> findings.md)
- REFLECTION MATRIX via a constant (a+r) table: reflect axis across a DATA bar b with
  REF[a,r]=Equal(a+r_const, 2b); per-source choice of bar = a per-r threshold thr[r]. No Gather, no
  shift chain. Pairs with the TRANSPOSE-UNIFIED trick: handle H/V orientations with ONE reflection by
  Where(horiz, plane, plane^T) before and Where(horiz, res, res^T) after.

## Hidden-set assumptions
Fixed 15x15 (all 266); a 2-rectangle box + interior 5s; reflect across nearer parallel bar, distance
preserved; orientation by which axis has the fuller 2-line. Held 266/266 over train+test+arc-gen.

## r151 u8 partial golf (claude-derive) — 11297 -> 9724 (+0.15)
Reflection/symmetry overlay 15x15. LOCKS f16/f32: twosF/fivesF=Einsum(input) f32; twos f16
(ReduceSum rowc/colc + Einsum cone); fives/fivesT/fivesU f16 (fivesU = Einsum reflU input); REF
f16 (Einsum input); reflU=Einsum. RECOVERS u8 (post-bool tail): reflUb=Greater(reflU,half) BOOL
decouples -> reflUf=Cast(bool->u8), reflT=Transpose, out5=Where(horiz,reflUf,reflT),
fiv=Mul(five16u8,out5), boxv=Mul(two16u,twosu) [twosu=Cast(twosF->u8)], Vcolor=Add, Vfin=Add(.,one16u)
-> dropped Vu8 cast, Pad reads Vfin. SPLITS: two16 (f16 coord Muls twoRtop/twoRbot/twor + u8 boxv),
one16 (f16 nearBot Sub + u8 Vfin); five16 u8-exclusive. 266/266. OUTPUT STAYS BOOL (net ends
Pad->padded u8 -> Equal(padded,pal u8) -> output bool) - do NOT retype output here (vs task3/226
which end at Pad=output). half16 stays f16 (reflUb/rhb Greaters).
