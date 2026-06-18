# task355 — most-outlier-region's color (RULE CRACKED 267/267 cheap form, but BUILD FLOORS ~7500 > current 5893, DRY) @5893

VARIABLE size (10x13 .. 18x19), output FIXED (1,1) = a single color. Already auto-golfed
nemotron 11795 -> 5893 (the current net uses ArgMax + **MatMulInteger** + Where + Pad). Not a wall task.

## RULE (numpy 267/267, the CHEAP exact form — a real improvement over the prior handoff's bbox build)
The grid is a patchwork of SOLID-color rectangles; a sprinkle of the least-frequent color = "outlier".
Output = the dominant (non-outlier) color of the rectangle containing the MOST outlier pixels.
  - outlier = argmin over colors of count (ALWAYS unique across 267 — no tie).
  - because regions are SOLID rectangles, `rowHas_c` (rows where color c appears) is already the
    CONTIGUOUS bbox row-range == rowIn_c — **NO enclosure / CumSum needed** (a fully-outlier-replaced
    rectangle row never happens: outlier count 3-7 vs row width 5-15). Same for colHas_c.
  - score_c = #outlier pixels inside bbox(c) = `rowHas_c @ OUT @ colHas_c`  (OUT = outlier mask (H,W)).
    A pure quadratic form: P = einsum('ncr,nrk->nck', rowHas, OUT); score = einsum('nck,nck->nc', P, colHas).
  - color 0 IS a valid region — do NOT exclude it (exclude_zero=False gives 267/267; excluding 0 drops
    to 250/267). Exclude ONLY the outlier channel (score -= BIG*outlierOneHot).
  - winner = argmax_c score_c (no argmax tie across 267 -> Equal(score,ReduceMax) selects exactly one).
  - output: winnerOneHot (1,10) -> reshape (1,10,1,1) uint8 -> Pad to (1,10,30,30) value 0 (= the 1x1
    one-hot placed at (0,0); output FREE).

## WHY DRY (floors ~7500 > 5893, structural — do NOT rebuild without a new primitive)
All-f32 minimal build: OUT (1,30,30)=900*4=3600B is half the cost; rowHas/colHas/P (1,10,30)=300 each.
Total memory ~7490B + ~20 params ~= 7508. That LOSES to the current 5893 by ~1600.
  - f16 does NOT help: each Cast ADDS a named tensor (the f32 original stays named); casting the full
    input to f16 first names a (1,10,30,30)=18000B plane.
  - Cropping the 30x30 to a static 20x20 does NOT help: reductions off the FREE 30x30 input yield
    30-sized results, so cropping them ADDS a named slice (not replace); and Slicing the input names a
    (1,10,20,20)=16000B plane.
  - The current 5893 net already uses **MatMulInteger** (int8 masks, 1B/elt) — exactly the trick that
    makes this segmentation cheap. A by-hand MatMulInteger juggle (int32 outputs eat the savings back)
    has no clear headroom over 5893; this is fiddly-search territory where automated golf already won.

## VERDICT: DRY-recorded. The exact cheap rule above is the asset (saves the next agent the derivation).
REOPEN only if: (a) a cheap int8/MatMulInteger profile-matmul template appears in findings, or (b) a
way to produce the (30,30) outlier plane + (10,30) profiles in <=1B/elt WITHOUT a full-input cast.
Hidden-set: solid-rectangle patchwork + sparse unique outlier; the quadratic-form rule is principled
and held 267/267 incl arc-gen, so even the current MatMulInteger net is very likely hidden-safe.

## PASS 9 (claude-derive, tick67) — 5604 -> 2853 (+0.675) ADOPTED
**Lever: contiguous-span = ReduceSum(presence-mask).** The net found each color's bbox span via
ArgMax(rowHas)=rmin + ArgMax(rowHas*arange30)=rmax + (rmax-rmin+1)=bh — needing the (1,10,30) `*_arange`
planes (600B each) AND `*_h16` casts (600B each). But rowHas/colHas are 0/1 masks, and the WINNER region
is a solid contiguous rectangle, so its span == **ReduceSum(rowHas)** (count of active rows). Verified
end-to-end 267/267: bh=ReduceSum(rowHas,axes=[2]), bw=ReduceSum(colHas,axes=[2]) gives identical winners
(span!=sum on non-winner/background colors every example, but they never win). This (a) collapses the
rmin/rmax/arange-mul machinery into ONE ReduceSum per axis, and (b) lets the entire (1,10) decision chain
stay f32 — so the three `*_h16` casts (counts_h16/row_act_h16/col_act_h16) all drop. Only row_act/col_act
(1,10,30 f32 = 1200B each) survive as the input-coupled entry fee. New cost 2853 ≈ that 2400 floor + tiny
(1,10) tail. The stale notes feared "build floors ~7500" — wrong; this is the real floor and we're at it.
scratch_task355_spansum.py. 4 dry passes overturned.
