# task218 — fleet build, einsum-modernized (cost 13514, was 16484, +0.20) [claude-derive]

Fleet-origin opset-11 graph (v-names, no local scratch). r38 surgery:
- Conv(input, chiota)@30 (3600B) + Slice 21x21 -> dummy-operand einsum
  "ih,bchw,jw,c,x->bxij" at (1,1,21,21) (E21 eye 630 params).
- opset 11 -> 14: all 10 ReduceSum + 9 Unsqueeze converted from
  axes-ATTRIBUTE to axes-INPUT (4 shared tiny i64 inits).
266/266 local. NOTE: solved_onnx/task218.onnx had gone STALE (23.2K,
an older variant) vs the live zip model (16.5K) — when patching
fleet-origin tasks always pull the model FROM submission.zip, and
re-check other solved_onnx files against the zip before surgery.

## r109 (06-14) PARK — clean rule derived, but a principled rebuild FLOORS at current cost
RULE (numpy 266/266): the colored region (nonzero bbox) is a grid of solid axis-aligned blocks
(irregular widths). Output = the block-color matrix = collapse consecutive IDENTICAL rows to one and
identical cols to one (2D run-length compaction); output dims = (#distinct row-bands)x(#col-bands), 2..3.
WHY NOT REBUILT (refined headroom law): the output construction is cheap (compaction-selector crop, the
213 rank trick in 2D), but detecting band boundaries = "row r != row r-1" needs comparing full adjacent
rows across all (channel,col) = a value plane Einsum('nkrw,k->nrw') (1,30,30=3600B) + row-shifted copy +
Abs(diff), ~11K of (1,30,30) planes for rows + similar for cols -> a correct build floors ~12-14K ~=
current 13514. NO headroom. UNLOCK = a cheap adjacent-row-difference detector (collision-free per-row
signature) that avoids the value plane; until then DO NOT rebuild. (Same class as 202/228: clean rule,
plane-heavy construction = at floor.)

## r185 (claude-derive 2026-06-15) F16 DTYPE-DEMOTE 13514 -> 9336 (+0.37), 266/266 exact
The r109 "principled rebuild FLOORS at 12-14K -> DO NOT rebuild" verdict was about REBUILDING
the rule; it never tried a pure DTYPE demote of the existing einsum-modernized net. The whole
f32 chain (memprof: float32=11884 of 12838 mem) holds ONLY colors 0..9 / occupancy 0/1 /
squared-diff sums (<=1701, < 2048) / band indices (<=21) -- ALL f16-EXACT. `scratch_task218_f16.py`.
- v36 = Einsum(E21,input,E21,chioEx,onef) is the SOLE input-coupled tensor -> KEEP f32
  (input-reader floor; mixed-dtype einsum errors so can't make it f16 without casting the
  full f32 input = +18KB). Insert v36h = Cast(v36->f16); rewire ALL 13 v36-consumers
  (2 ReduceSum + 2 Conv + 9 GatherND) to v36h.
- Demote every downstream f32 init (k_row/k_col/v0/v1/v2/v3/v7/v9) + value_info to f16; KEEP
  einsum operands f32 (E21x/chioEx/onefEx). Flip the 4 bool->f32 Casts (to=1) to to=10.
  Declare graph output f16 (output is FREE regardless of dtype; grader thresholds >0.0 and
  f16 holds the 0/positive-int one-hot exactly).
- All ops have f16 kernels at opset 14 (already opset 14): Conv/CumSum(lever-H)/ReduceSum/
  ArgMax/Equal/Where/GatherND/OneHot. params unchanged (676; element count is dtype-invariant).
  mem 12838 -> 8660 (f32 11884 -> v36 1764 + v36h 882 + 5060 f16; int64 744 + bool 210 stay).
- LESSON (-> findings): a "rebuild floors at cost" PARK verdict does NOT imply the net is
  dtype-mined. Fleet einsum-value-plane nets that were only "einsum-modernized" (opset 11->14)
  still carry a full f32 downstream chain. Keep the 1 input-coupled einsum f32, Cast->f16 once,
  demote the rest. Same family worth scanning: any high-cost net whose memprof is f32-dominated.

## r198 (claude-derive 2026-06-15) ReduceSumSquare FUSION 9336 -> 7656 (+0.198), 266/266 byte-identical
`scratch_task218_rss.py`. The per-row/col edge energy was `v46 = Mul(v45,v45)` (square, [1,1,20,21]
840B) then `v47 = ReduceSum(v46, axis=3)` — square-then-sum IS **ReduceSumSquare**. Fuse both
directions to drop v46 + v56 (1680B). Byte-identical: v45 is an exact integer color-difference in
[-9,9] (k_row/k_col are ±1 diff kernels on f16 colors 0..9), v45²≤81, axis-sum ≤ 21·81 = 1701 <
2048 → f16-exact either way. **f16 ReduceSumSquare with axes-ATTRIBUTE is gate-mode legal (opset 14,
probe-verified byte-exact under DISABLE_ALL).** Floor now = the input-reader-f32 wall v36 (1764) +
v36h (882) = 2646B + v45/v55 diff planes (1680) + GatherND reads — the wall dominates, marginal beyond.
DEPRECATE the session-summary "var-output" tag: output is the small band-compaction matrix (2–3 sq),
NOT 30×30. NEW reusable trick (→findings): fuse any `Mul(x,x)`→`ReduceSum` into `ReduceSumSquare`.

## r215 DRY (claude-derive, 7656, no change) — FLOOR RE-CONFIRMED (confirms r109 PARK)
Audited for a 4th win after the r198 ReduceSumSquare fold. Every chunk is walled:
- v36 f32 [1,1,21,21] 1764B = the MINIMAL crop-fronted input-reader (Einsum does channel-collapse +
  21x21 crop in one pass; a [1,1,30,30] collapse would be 3600B — current is already smaller). f32 is
  forced by the f32 `input`; its SOLE consumer is the Cast to v36h. f32-INPUT-READER trap.
- v36h f16 882B = working plane, 13 consumers (2 ReduceSum, 2 Conv, 9 GatherND). Dropping it (feed
  consumers v36 f32 directly) balloons every downstream output to f32 — keeping the f16 Cast is net
  cheaper. 2646B (v36+v36h) is the floor for "f16 value plane at 21x21 from f32 one-hot input".
- v45/v55 f16 [1,1,20,21]/[1,1,21,20] 840B each = Conv(v36h, [-1,1] diff kernel); SOLE consumer is
  ReduceSumSquare (boundary energy). Must stay f16 (signed diff pre-square; u8 underflow-wraps). The
  full plane is needed for the over-21-columns reduction. No crop, no CSE.
- 9 GatherND->Cast(i32)->OneHot->Reshape->Mul->Mul assembly cells = tiny memory ([1,10,1,1/1,3]),
  high node count but ~0 cost; gates already factored (v75/v87/v99 x v76/v88/v100 computed once).
CSE scan: 0 exact-dup nodes. slack 1.40 is vs the simpler downsample/crop FAMILY floor (1882); this
bar-detection downsampler's floor is ~7656. Don't re-pass for dtype/CSE/crop — all swept.
