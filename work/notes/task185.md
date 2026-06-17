# task185 — lattice -> 3x3 corner-uniformity downsample (13684 -> 12008, +0.13, claude-derive)

VIRGIN-ish: 3 prior "dry" passes were AUTOMATED-lane ONNX INFRA FAILURES (handoff shows
`Node id 'output' is reserved` + opset-10 Pad input-arity errors) = FALSE dryness; the rule
was never actually cracked before. `scratch_task185_lattice3x3.py`. NOT a wall task.

## RULE (numpy 267/267)
Input 27x27 (period-4 lattice, gridlines at 3,7,11,15,19,23) or 29x29 (period-3, lines at
2,5,8,...,26). Gridline color G = the most-frequent NONZERO color. Special colored markers
(color not in {0,G}) sit at lattice intersections and ALWAYS span EXACTLY a 4x4 grid of
marker points (distinct rows x distinct cols = 4x4, all 267). 2 or 3 special colors present.
Output 3x3:
  out[I][J] = the common color of cell (I,J)'s FOUR CORNER markers if all four agree (!=0),
              else 0.
i.e. a 2x2-corner-uniformity reduction of the 4x4 marker grid M (M[i][j] = color at the i-th
marker-row / j-th marker-col intersection, 0 if that intersection is empty/G). An empty
intersection inside the 4x4 (G, e.g. tr0 (11,11)) -> 0 -> its cells fail uniformity. Colors
do NOT form rectangles (tr3 color-2 is an L), so the genuine 4-corner-AND is required (a
row/col bbox or row-cap-col-color guess both FAIL: row-cap-col is only 166/267).

## BUILD (12008 = 51 params + 11957 mem; opset 14)
- G = ArgMax over channels of nonzero counts (ReduceSum(input,[2,3]) off the FREE input, ch0
  zeroed). V = Conv(input, arange 0..9) value plane (1,1,30,30) f32 [3600 = HALF the cost].
- special mask (uint8): keep = (V>0.5) & (V!=G) via nz=Greater, eqG=Equal, notEq=Not, And;
  Cast uint8 (ReduceMax needs uint8 — bool ReduceMax is REJECTED by ORT, uint8 OK).
- rowHasU/colHasU = ReduceMax(keepu) per axis -> which rows/cols hold a special.
- SELECTION MATRICES SR,SC (4,30): cumsum the has-vector, SR[i,r] = has[r] & (cumsum[r]-1==i)
  (r114 stream-compaction + r123 transport, now 2-D). M = SR @ V @ SC^T via TWO 2-operand
  einsums (`abrc,ir->abic` then `abic,jc->abij`) -> (1,1,4,4). G at empty intersections zeroed
  in the tiny 4x4 (Equal(M,G) -> subtract) — no full Vspec plane.
- 2x2 reduction: mx=MaxPool(M,2,1); mn=-MaxPool(-M,2,1); out3 = mn * Equal(mn,mx) (1,1,3,3).
- emit: oh3 = Equal(out3, arange0..9) (1,10,3,3); Pad oh3 -> (1,10,30,30) with 0 DIRECTLY into
  "output" = FREE (no named 30x30 plane).

## FLOOR ~12K (slack 2.288 is INFLATED — peers are simple crops task130@674/task111@797, NOT
variable-lattice 4x4-extract). Two structural floors, each irreducible:
 - VALUE PLANE: Conv on f32 input MUST output f32 (1,1,30,30)=3600. f16 needs a Cast (names
   BOTH the f32 Conv out AND the f16 = worse). One-hot selection (1,10,4,30)=4800 is worse.
 - SPECIAL DETECTION ~4500: 2 comparisons (bool 900 ea) + combine + uint8 for the reduce.
   value-masking V*notEqG needs an f32 mask (3600 ea) = far worse; profiles (rowProfile*keepch)
   = 4800 > 4500. Projections MUST exclude G (else all gridline rows look special).
The 13684 fat net was fat for the SAME reason. REOPEN only with a sub-f32 value-plane trick.

## NEW primitive (findings.md r125): DOWNSAMPLE-SPARSE-LATTICE-TO-DENSE-KxK via 2-D selection
matrices: markers at VARIABLE lattice positions spanning a KxK sub-grid -> dense KxK = SR@V@SC^T
where SR/SC (K,30) are cumsum selection matrices picking the K marker rows/cols. The 2-D
generalization of r123 transport. + RE-ONEHOT-THEN-PAD-INTO-OUTPUT (re-onehot the tiny KxK,
Pad the one-hot with 0 straight into "output" — free, no 30x30 plane).
FOOTGUN (cost the first 0/267): a KxK (K<30) output is graded as the one-hot in the TOP-LEFT
with everything OUTSIDE ALL-ZERO (all 10 channels 0), NOT channel-0=1. Pad the ONE-HOT with 0
(all channels 0); padding a VALUE plane with 0 lights channel 0 everywhere (wrong).

## HIDDEN-SET: G=mode-nonzero, markers at lattice intersections spanning exactly 4x4, output =
4-corner-uniformity. Held 267/267 incl arc-gen (the sampler). Robust: closed-form, no LUT, fully
general to any in-grid lattice position. >4x4 special span would need a bigger pool (would mis-size
the 3x3) but arc-gen never produces it.

## DRY (claude-derive, r174) — V is input-locked; masks near-minimal
12008 cost. Dominant: V [1,1,30,30] f32 3600B = Conv(input, War[arange]) value plane. INPUT-
COUPLING WALL: Conv output dtype = f32 graph input; can't f16 it (casting input adds 18000B;
casting V's output ADDS a 1800B plane on top of the 3600B f32 Conv output). Same wall as
task069 xc32 / task019 V0. The 5 marker masks (nz=V>0, eqG=V==G, notEq, keep=nz&!eqG, keepu) =
~4500B are all bool/u8 (1B, minimal); reducing below 4-5 planes blocked (no AndNot op; ReduceMax
needs u8 not bool so keepu stays). Reduction half (CumSum x2 -- F16-BLOCK locked f32 anyway,
but tiny 120B; Einsum M1/Mall; RS/CS [4,30]) is all small. 4x4-marker-grid structure is already
exploited. No lever > ~ -900B (+0.07, fiddly/uncertain). 5 passes. Parking.

<!-- team-merge-note -->
## team-merge adoption (2026-06-16): cost 12008→6130 (+0.672 pts)
Adopted byte-exact net from `submission-from-team/` (local train+test+arc-gen exact; opset 17).
- ops: Gatherx9, Equalx7, Wherex5, Einsumx4, Greaterx4, Andx4, Squeezex3, Castx2, Subx2, TopKx2
- working mem by dtype: f32:5324B, bool:357B, i64:208B, f16:136B
- dominant tensor: colour_grid [1, 1, 30, 30] f32 (3600B)
- optimization landed on: low-precision f16 planes; works on ~3x3 crop, Pad to 30 (output-free); reduced-channel intermediate C=1; Einsum/Conv value-plane collapse; reduction-based feature extraction
