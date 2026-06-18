# task310 — crop the marker frame out of a busy periodic background (25739 -> 14269, +0.59) [claude-derive]
# (was PARKED as "solid frame in a BUSY PERIODIC bg -> occupancy detect misfires, needs a LOCAL 2D
#  rect/anomaly detector" — SOLVED here with an EXACT-HOLLOW-RECTANGLE detector, no 2D conv needed.)

Rule (numpy-verified 266/266): the grid is a busy PERIODIC field of small colors plus full-grid
separator rows/cols. Drawn on top is ONE rectangular FRAME (a hollow rectangle, marker color appears
ONLY as that frame's perimeter). Output = crop to the frame's FULL bbox (border INCLUDED), at origin.
Output is always a small SQUARE, sizes {5,6,7,8} over all 266 (independent of grid size).

## Detector — THE BLOCKER, now solved (266/266, UNIQUE)
task29's full-edge test (maxrowcount==#occ-cols & maxcolcount==#occ-rows) gives 4-5 FALSE candidates
here: the periodic separator grids have many full rows/cols that pass it. The fix = add count==perimeter:
  marker = nonzero color c with  maxrowcount(c)==EW(c)  AND  maxcolcount(c)==EH(c)
           AND total_count(c) == 2*EH + 2*EW - 4  (exact perimeter)  AND  EH,EW >= 3,
where EH,EW are the bbox EXTENT (r1-r0+1), NOT #occupied rows/cols.
- count==perim rejects the separator grids (their cell count vastly exceeds any perimeter).
- EXTENT (not #occ) is REQUIRED: with #occ the test admits a 2nd gappy background color in 18/266
  (gappy color has #occ < extent so its #occ-based "perimeter" coincidentally matches its count).
  Using extent, a gappy color's maxrow != EW, so it's rejected. (#occ version scored 248/266.)

## Construction (14269)
- per-color row/col counts rc,cc = Einsum('nkrw->nkr'/'nkw') (f32) -> Cast f16 (small ints exact).
- occupancy ro,co = Min(rc/cc,1). last occ r1=ReduceMax(iota*ro). FIRST occ via REVERSED iota:
  r0 = 29 - ReduceMax((29-iota)*ro)  -- 1 plane/axis, cheaper than masked-min iota+(1-occ)*99 (3 planes).
- EH=r1-r0+1, EW=c1-c0+1. cnt=ReduceSum(rc). perim=2*EH+2*EW-4.
- valid(1,10) = (maxrow==EW)&(maxcol==EH)&(cnt==perim)&(EW>2.5)&(EH>2.5)&colmask0  (f16 Mul of bools).
- bbox scalars via Einsum('nk,nk->n',valid,r0/c0/EH/EW) -> f32. offset = r0 directly (full bbox).
- SMALL bounded output: shift matrices SR,SC are (1,9,30) [cap=9 > observed max frame 8], extract
  ext=Einsum('nkrw,nar,nbw->nkab',input,SR,SC) -> (1,10,9,9), then Pad -> output (1,10,30,30).
  Bounding the output index to 9 (not 30) shrinks the f32 selectors + extract from ~9000 to ~5000.

cost 14269 (params 129, mem 14140). vs cap=30 direct-to-output build = 18224 (the safe, no-margin
version — kept in scratch history; cap=9 is the banked one).

## Reusable primitives (-> findings.md)
- EXACT-HOLLOW-RECTANGLE DETECT (frame in a busy/periodic bg): marker = color with
  maxrowcount==EW & maxcolcount==EH & count==2*EH+2*EW-4, EXTENT-based (r1-r0+1, not #occ).
  count==perim is what beats periodic separator grids; extent (not #occ) is what beats gappy colors.
- REVERSED-IOTA FIRST-OCCUPANCY: r0 = 29 - ReduceMax((29-iota)*occ) — 1 plane vs 3 for masked-min.
- SMALL BOUNDED-OUTPUT CROP: when output is bounded (here <=8), size the shift-matrix output dim to
  cap+margin and Pad to (1,10,30,30); selectors (1,cap,30) + ext (1,10,cap,cap) << (1,30,30) selectors.

## Hidden-set assumptions
Exactly one hollow-rectangle frame in a marker color appearing ONLY on its perimeter; output = its
full bbox at origin. Frame size in {5,6,7,8} over all 266 arc-gen-included examples (discrete, NOT
grid-scaled) -> cap=9 selectors (margin +1). If the hidden set has a frame >9 this breaks (Kaggle
verify would REVERT); the cap=30 variant (18224, +0.35) is the zero-risk fallback. Held 266/266 local.

## r216 WIN — OneHot-fold selector bool (14269 -> 13699, +0.041, claude-derive)
Same lever as t091/t029/t177 (see findings.md r216 ONEHOT-FOLD). SRt[1,9]->Equal(iotar[1,1,30])->SR_b
bool->Cast->SR f32 feeding terminal Einsum(input,SR,SC). Replaced with OneHot(Cast(SRt,int32),depth=30).
BYTE-IDENTICAL, NOT WALL. Builder /tmp/onehot_fold.py.

<!-- team-merge-note -->
## team-merge adoption (2026-06-16): cost 13699→7933 (+0.546 pts)
Adopted byte-exact net from `submission-from-team/` (local train+test+arc-gen exact; opset 18).
- ops: ArgMaxx4, Castx3, LessOrEqualx3, Addx3, Wherex2, Equalx2, ReduceMaxx2, Clipx2, Gatherx2, Convx1
- working mem by dtype: f32:3712B, u8:2229B, bool:1637B, i64:304B
- dominant tensor: colour_index [1, 1, 30, 30] f32 (3600B)
- optimization landed on: low-precision u8 planes; works on ~1x1 crop, Pad to 30 (output-free); reduced-channel intermediate C=1; Einsum/Conv value-plane collapse; reduction-based feature extraction

## tick66 (claude-derive, 2026-06-17): FLOOR-AUDIT, DRY. cost 7917.
Examined for cheap dtype/structural levers — all dominant planes mandatory:
- colour_index f32 (1,1,30,30) 3600 = Conv(input,wt) value plane, consumed only by Cast->u8 but
  FLOORED: Conv output is f32-input-coupled; full 30×30 needed for both marker detection AND the
  data-dependent Gather crop. ArgMax-over-channels alt = int64 (7200, worse); f16 impossible (input f32).
- colour_index_u8 900 needed (Equal mask + Gather crop, both u8).
- marker_mask bool 900 (Equal output) + marker_mask_u8 900 (Cast for the 2 ReduceMax). PROBED:
  ReduceMax does NOT accept bool in local ORT -> the u8 cast is load-bearing. Per-color Einsum/ReduceMax
  projection alternatives cost MORE (2×1200 f32 vs 1800). Reduce-before-cast blocked (ReduceMax bool).
- onehot_crop bool (1,10,8,8) 640 = final one-hot at MAX crop 8×8 (output sizes {5,6,7,8}); feeds
  Pad->output (free). Floored at max size.
VERDICT: floored at 7917; 3→4 dry. Remaining headroom would need an algorithmic rebuild of the
detection, not a quick golf.
