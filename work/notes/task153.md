# task153 — interlocking jigsaw overlay (cost 20583 -> 8393, +0.90)

Rule: two colored pieces (bboxes <= 3x3, 9 cells total) on 10x10; output 3x3
= the unique translation-only exact tiling of the two pieces. Verified
265/265, never ambiguous.

Construction:
- Colors: cA = ArgMax(present nonzero channels), cB = sum(ch*present) - cA.
- Piece masks read via **dynamic 3-axis Slice straight off input**:
  starts=[ch, r0, c0] (per-channel profile ReduceMax+ArgMax), size 1x3x3 —
  36B tensors, no crop, no Conv; other piece can't contaminate (different ch).
- All 9 in-canvas shifts of a 3x3 plane via two tiny MatMuls against const
  shift-matrix stacks Sr (3,1,3,3) and Sc (1,3,3,3) -> (3,3,3,3) = 162B.
- Brute force 81 placement pairs: S = A4(9,1,3,3) + B4(1,9,3,3);
  valid iff ReduceMin(S)==1 AND ReduceMax(S)==1 (clipped placements lose
  cells -> some 0; overlaps -> 2; both auto-fail). f16 ReduceMin works.
- Recover: wA/wB = ReduceMax of ok over the other axis; V = cA*sum(wA*A4)/nA
  + cB*sum(wB*B4)/nB (normalization guards same-output multi-solutions).
- Pad(value=100) to 30x30 + Equal palette bool output.

Params 114, memory 8279. NOTE opset-14 gotcha: ReduceMax/Min take axes as
ATTRIBUTE; only ReduceSum takes axes as input.

## v2 (cost 5333, was 8393, +0.45) — einsum retrofit
- validity test restructured: valid <=> sum(A_i)+sum(B_j)==9 AND
  einsum("iaxy,ajxy->ij", A4, B4)==0 (overlap) — kills the (9,9,3,3)
  Add stack + ReduceMin/Max (1.9KB -> ~0.6KB). f16 einsum runs fine in ORT.
- finish: Equal at (1,10,3,3) bool + free bool-Pad replaces the
  Pad(value=100)-to-30x30 f16 plane (1800B -> 108B). The old pad-then-
  free-Equal finish only wins at K>=14; at K=3 it was pure waste.
- einsum gotcha: output subscripts must be size-compatible — reusing the
  3-wide x as a "size-1" output dim produced (9,9,1,3) and a runtime
  buffer mismatch. Keep contracted dims out of the output; reshape after.

## claude-derive DRY (2026-06-16): at structural floor.
memprof: 5201 mem + 130 params. Dominant = t28[1,10,30,1] + t29[1,10,1,30]
f32 = 2400B (46%), the per-channel row/col presence profiles
(ReduceMax(input,axis3/axis2) -> ArgMax for each piece's r0/c0).
LOCKED f32: reduction of the f32 `input` is f32. Demote backfires (Cast-after
keeps the 1200B f32 AND adds the 600B f16 = net +600). Shrink-to-10-rows
backfires (Slice-before input makes a 3000B+ intermediate). Profiles for all
10 ch are needed (colors unknown until their ArgMax). 2400B is OPTIMAL given
f32 input. Back-half placement search (~2800B small f16 planes t51/t54/t55/
t64/t65/t69/t77/t78) is float-locked: every 0/1 mask feeds Einsum/Mul/Div/
ReduceSum partners -> u8 demote needs boundary casts >= bytes saved. Slack 1.90
illusory (peer floor 797 from simple-crop tasks; t153 is an 81-placement jigsaw
solver). Floored; needs a cheaper r0/c0 primitive, not a dtype/fold pass.
