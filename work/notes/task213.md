# task213 — bar-stack to KxK (20091 -> 12265, +0.49) [claude-derive]
# (parked in memory as "sequence-stack var #bars->KxK, complex". Tractable: rank via pairwise-less,
#  one outer-product einsum, orientation blend on SMALL factors.)

Rule (numpy-verified 265/265): input has several 1-thick BARS (a color confined to a single ROW =
Horizontal, or a single COLUMN = Vertical) plus other (multi-row/col) shapes. Output = a K x K square
(K = #bars) stacking the bar colors in position order:
  - H orientation (more single-row colors): each color is a ROW, top-to-bottom by row position.
  - V orientation (more single-col colors): each color is a COLUMN, left-to-right by col position.
Orientation = whichever has more bars (H 146, V 119 of 265). K<=7. Non-bar shapes are ignored.

## Construction (12265)
- per-color occupancy rowhas/colhas (Min of Einsum counts). noccr=ReduceSum(rowhas)=#occ rows.
  bar masks: isH=(noccr==1)&colmask0, isV=(noccc==1)&colmask0. nH=ReduceSum(isH), nV=ReduceSum(isV).
- positions pH=ReduceMax(iota*rowhas) (the single row of an H bar), pV likewise.
- RANK WITHOUT A SORT OP (pairwise-less): rank_c = #bars c' with pos[c']<pos[c]:
    lt[c,c'] = Less(p as (1,1,10), p as (1,10,1));  rank = ReduceSum(lt * isbar[c'(1,1,10)], axis c').
  cc[c,i] = isbar[c] * Equal(rank_c, i)  -> (1,10,8): channel c is active at output index rank_c.
- ONE OUTER-PRODUCT EINSUM + orientation blend on SMALL factors (the cost trick):
    out[c,i,j] = Ai[c,i]*Bj[c,j],  Ai = sel?Hcc:imaskV,  Bj = sel?jmaskH:Vcc,  sel=(nH>=nV).
    (H: Hcc[c,i]*jmaskH[j] = color-by-row; V: imaskV[i]*Vcc[c,j] = color-by-col.)
    ext=Einsum('nci,ncj->ncij',Ai,Bj) (1,10,8,8), Pad->output.

## KEY COST LESSON (-> findings.md): blend the SMALL factors, not the big planes
First build computed outH AND outV as full (1,10,8,8) and blended -> FIVE (1,10,8,8) planes = 21838
(WORSE than the 20091 original!). Rewriting the orientation choice as a blend of the (1,10,8) factors
Ai,Bj BEFORE the single outer-product einsum -> ONE (1,10,8,8) plane = 12265. RULE: when two variants
share an outer-product/einsum tail, select the operands (small) and run the einsum ONCE; never compute
both full outputs and blend them. Floor now = the per-color (1,10,30) detection planes (~6000) + ext.

## Reusable primitives (-> findings.md)
- PAIRWISE-LESS RANK (no sort/CumSum): rank_c = ReduceSum_{c'} (pos[c']<pos[c]) * ismember[c'], via
  Less(p[1,1,N], p[1,N,1]). Then place item c at output index rank_c with Equal(rank_c, iota).
- ORIENTATION BLEND ON OPERANDS: out=Ai*Bj with Ai,Bj = sel?(H factors):(V factors); one einsum.

## v3 (cost 12265 -> 6466, +0.64) [claude-derive] — detection collapse + f16 tail
Same rule/logic; four cost cuts, all preserving 265/265:
- OCCUPANCY DIRECTLY via ReduceMax: rowhas/colhas = ReduceMax(input, axis) on the one-hot input
  gives 0/1 occupancy in ONE f32 (1,10,30) plane — kills the old ReduceSum-count -> Cast -> Min(.,1)
  threshold chain (was rcF f32 1200 + rc f16 600 + rowhas f16 600 = 3000B/axis -> now 1200B/axis).
- KEEP THE FORCED-F32 PLANE, no f16 copy: ReduceMax of f32 input is f32 (unavoidable; a f16 Cast
  would name BOTH planes = worse). Its only consumers are TINY (noccr=ReduceSum->(1,10), pH=einsum
  ->(1,10)), so run THEM in f32 — drops the (1,10,30) f16 copies entirely (-1200B), costs ~+80B of
  scalar f32. (Cast bool->f16 only at the Less/Equal boundary so the (1,10,10) lt stays f16.)
- POSITION via einsum: pH = einsum('ncr,r->nc', rowhasF, iota30) replaces Mul(iota,has)->ReduceMax
  — folds away the (1,10,30) iota-weighted plane (-600B/axis). For a bar (noccr==1) the sum == the
  single index; non-bars are weighted out of the rank by isbar so the sum-vs-max difference is moot.
- RANK FOLD: rank = einsum('ncd,nd->nc', lt, isbar) replaces Mul(lt,isba)->ReduceSum — kills the
  weighted-lt (1,10,10) plane Hwlt/Vwlt (-200B/orientation).
- ext one-hot at 8x8 in f16 not f32 (products of 0/1 masks are exact in f16); drop the pre-einsum
  f32 casts Aif/Bjf (-640B) and halve the 2560->1280 plane. output declared F16, free bool-Pad.
Floor now = ext (1280) + the two forced-f32 detection planes (2400) = 3680B; rest is sub-200B blend
factors. REOPEN only with a sub-f32 occupancy trick or a channel-0-dropped ext (1,9,8,8) (~-128B).

## Hidden-set assumptions
Bars are exactly the single-row / single-col nonzero colors; orientation = the majority; output KxK
with colors stacked by position; K<=7 (cap=8, margin +1). Held 265/265 over train+test+arc-gen.
