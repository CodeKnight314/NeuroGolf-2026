# task085 — dash the middle row of each height-3 bar (RULE CRACKED 265/265, but BUILD FLOORS HIGH ~ +0.18, SKIP) @19284

NOT an identity (the old "identity RED HERRING" label was wrong — output never equals input, 0/265).
VARIABLE size 8-10 rows x 20-30 cols, samesize, full palette. MISSING from canon. Rule verified 265/265.

## RULE (numpy 265/265)
The grid holds solid monochromatic rectangles, EVERY one exactly HEIGHT 3 (max vertical run = 3 across
all 265). For each rectangle, its MIDDLE row is "dashed": cells at ODD offset from the rectangle's LEFT
edge are set to 0 (even offsets, incl. both edges for odd-width rects, are kept). Top/bottom rows of
the rectangle are untouched. Everything else unchanged.
  mid[r,c] = V[r,c]!=0 AND V[r-1,c]==V[r,c] AND V[r+1,c]==V[r,c]    (interior of a height-3 vrun = THE
             middle row, unique because all bars are H=3)
  dashed[r,c] = mid[r,c] AND ((c - leftEdgeOfHorizontalRun) is ODD)
  output = V with dashed cells -> 0.
Phase is per-rectangle (relative to each rect's left edge), NOT global: rects in one grid do NOT share
parity (global-absolute-parity rule scores only 73/265). So the left edge of EACH run is needed.

## WHY IT FLOORS HIGH (the dash phase is a segmented scan along the wide axis)
"odd offset from left edge" == per-run alternation == every equivalent form needs a segmented
scan / forward-fill along W (<=30):
  - dashed[c] = mid[c]·mid[c-1]·(1-dashed[c-1])  (sequential, W-step)
  - kept iff consecutive-mid-run-length ending at c is ODD  (reset-cumsum)
  - kept iff parity(c)==parity(L); parity(L)=run-start-col parity FORWARD-FILLED within the run
A Hillis-Steele forward-fill of run-start parity is f16-safe (carry-last-nonzero via
filled += (filled==0)*shiftRight(filled,2^k), no Max kernel needed) but costs ~5 steps x ~3 planes of
(1,1,10,30) + setup + uint8 re-onehot ~ floors ~16K. From 19284 that is only ~+0.18. A cummax form is
worse (the (H,W,W) broadcast = 9000 elts ~ 18KB, or f16-Max which local ORT lacks).

## VERDICT: SKIP unless a sub-scan parity primitive appears. Clean rule, fully verified, but the
segmented-scan dash phase is the floor and the headroom is ~+0.2. Build only if batching cheaply with
other scan-tasks or if a cummax/segmented-scan op becomes cheap. (Contrast the wins this session: those
had NO scan — closed-form per-line position or a single Equal-locate.)

## If built anyway: outval = V * (1 - dashed); re-onehot via uint8 Pad-sentinel (Equal(arange(0,10)))
on a 10x30 crop padded to 30x30; off-grid sentinel for the all-zero out-of-grid cells. Hidden-set:
all bars H=3, dash on the middle row at odd left-offset (held across train+test+arc-gen).

<!-- team-merge-note -->
## team-merge adoption (2026-06-16): cost 19284→12698 (+0.418 pts)
Adopted byte-exact net from `submission-from-team/` (local train+test+arc-gen exact; opset 13).
- ops: Convx4, Andx3, Castx2, Equalx2, Greaterx1, Modx1, Lessx1, Padx1, Wherex1
- working mem by dtype: f16:6120B, bool:4470B, f32:2040B
- dominant tensor: idx_f32 [1, 1, 17, 30] f32 (2040B)
- optimization landed on: low-precision f16 planes; reduced-channel intermediate C=1; Einsum/Conv value-plane collapse
